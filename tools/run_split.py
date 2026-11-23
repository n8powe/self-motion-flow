"""Build compact split shards in deterministic candidate order; verify before reclaiming staging."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import uuid

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BLENDER=Path("C:/Program Files/Blender Foundation/Blender 4.3/blender.exe")
MASTER=2026112401
SPLITS={"test_matched":(41,1000),"val_matched":(42,200),"fixation_test_matched":(43,500),"train_matched":(44,10000),
        "pilot_test_matched":(141,60),"pilot_fixation_test_matched":(143,20),"pilot_train_matched":(144,100),"dry_run_matched":(241,20)}
RESERVE=15_000_000_000
BLOCK=1024*1024


def sha(stream):
    digest=hashlib.sha256()
    while chunk:=stream.read(BLOCK):
        digest.update(chunk)
    return digest.hexdigest()


def file_hash(path):
    with path.open("rb") as f:return sha(f)


def write_json(path,data):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2))
    os.replace(temp,path)


def log(path,row):
    with path.open("a") as f:print(json.dumps(row),file=f,flush=True)


def validate_parent(p,split):
    s=json.loads((p/"scene.json").read_text())
    c=json.loads((p/"complete.json").read_text())
    if not (s["split"]==split and s["id"]==p.name and c["self_check_passed"] and
            c["scene_hash"]==s["scene_hash"] and c["config_hash"]==s["config_hash"]):
        raise ValueError(f"Parent provenance mismatch: {p}")
    payload=dict(s)
    stored=payload.pop("scene_hash")
    if hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()!=stored:
        raise ValueError(f"Invalid scene hash: {p}")
    expected={"complete.json","scene.json"}
    if (p/"geometry.npz").exists():expected.add("geometry.npz")
    conditions=["stationary","translating"] if "train" in split else ["absent","stationary","translating","rotating"]
    if s["conditions"]!=conditions or s["frames"]!=(10 if "train" in split else 16):
        raise ValueError(f"Incorrect clip design {p}")
    for cond in conditions:
        expected.add(f"cond_{cond}.npz")
        expected.update(f"{cond}/{i:04d}.png" for i in range(s["frames"]))
    actual={x.relative_to(p).as_posix() for x in p.rglob("*") if x.is_file()}
    if expected!=actual:raise ValueError(f"Incomplete parent {p}: {actual ^ expected}")
    size=s["reference_size"]
    frames=s["frames"]
    if size!=256 or s["fps"]!=90 or s["flow_steps"]!=[1,3,9]:
        raise ValueError(f"Invalid release grid or timebase {p}")
    for cond in conditions:
        with np.load(p/f"cond_{cond}.npz",allow_pickle=False) as bundle:
            depth=bundle["depth"]
            instance=bundle["instance"]
            if depth.shape!=(frames,size,size) or depth.dtype!=np.float32 or not np.all(np.isfinite(depth)&(depth>0)):
                raise ValueError(f"Invalid depth {p}/{cond}")
            if instance.shape!=depth.shape or instance.dtype!=np.uint8:
                raise ValueError(f"Invalid instance map {p}/{cond}")
            if not np.all((instance==255)|(instance<=len(s["diverse_objects"]))):
                raise ValueError(f"Unknown instance ID {p}/{cond}")
            if cond=="absent" and np.any(instance==0):
                raise ValueError(f"Target in absent condition {p}")
            for k in s["flow_steps"]:
                key=f"occluded_k{k}"
                if tuple(bundle[key+"_shape"])!=(frames-k,size,size) or bundle[key].shape!=(frames-k,(size*size+7)//8):
                    raise ValueError(f"Invalid packed mask {p}/{cond}/{key}")
    first=[file_hash(p/cond/"0000.png") for cond in conditions if cond!="absent"]
    if len(set(first))!=1:
        raise ValueError(f"Frame-zero identity failed {p}")
    for checks in c["checks"].values():
        q=checks["float32"]
        if q["max_px"]>1e-3 or q["worst_field_p999_px"]>1e-4 or q["valid_disagreements"]:
            raise ValueError(f"Reference precision failure {p}")


def archive(batch,tarpath,split):
    members={}
    parents=sorted(p for p in batch.iterdir() if p.is_dir())
    for p in parents:validate_parent(p,split)
    partial=tarpath.with_suffix(".tar.partial")
    with tarfile.open(partial,"w") as tf:
        for path in sorted(batch.rglob("*")):
            if not path.is_file():continue
            name=path.relative_to(batch).as_posix()
            members[name]=file_hash(path)
            tf.add(path,arcname=name,recursive=False)
        data=json.dumps(members,sort_keys=True).encode()
        info=tarfile.TarInfo("checksums.json")
        info.size=len(data);tf.addfile(info,io.BytesIO(data))
    if partial.stat().st_size>20_000_000_000:raise ValueError("Shard exceeds size cap")
    digest=file_hash(partial)
    with tarfile.open(partial) as tf:
        stored=json.load(tf.extractfile("checksums.json"))
        if stored!=members or {m.name for m in tf}!=set(members)|{"checksums.json"}:
            raise ValueError("Shard inventory mismatch")
        for name,want in members.items():
            if sha(tf.extractfile(name))!=want:raise ValueError(f"Shard readback mismatch {name}")
    if file_hash(partial)!=digest:raise ValueError("Shard digest changed")
    os.replace(partial,tarpath)
    return digest,len(parents)


def reclaim_verified_stage(stage,batch,tarpath,digest):
    if not stage.exists():
        return
    if stage.is_symlink() or stage.resolve().parent!=tarpath.resolve().parent or not stage.name.startswith("stage_"):
        raise ValueError("Unsafe staging path")
    if list(stage.iterdir())!=[batch] or batch.is_symlink():
        raise RuntimeError(f"Unexpected unverified content in {stage}; retaining staging")
    if file_hash(tarpath)!=digest:
        raise ValueError("Archive digest changed before cleanup")
    with tarfile.open(tarpath) as tf:
        stored=json.load(tf.extractfile("checksums.json"))
    paths=[p for p in batch.rglob("*") if p.is_file()]
    if {p.relative_to(batch).as_posix() for p in paths}!=set(stored):
        raise ValueError("Retained staging differs from sealed archive")
    for path in paths:
        if path.is_symlink() or batch.resolve() not in path.resolve().parents or file_hash(path)!=stored[path.relative_to(batch).as_posix()]:
            raise ValueError(f"Unverified staging member {path}")
    shutil.rmtree(stage)


def run(a):
    split_id,count=SPLITS[a.split]
    root=a.out.resolve()/a.split
    root.mkdir(parents=True,exist_ok=True)
    manifest=root/"shards.json"
    state=json.loads(manifest.read_text()) if manifest.exists() else []
    split="train" if "train" in a.split else "test"
    for index,row in enumerate(state):
        tarpath=root/row["tar"]
        if file_hash(tarpath)!=row["sha256"]:raise ValueError("Resume checksum failed")
        stage=root/f"stage_{index:04d}"
        reclaim_verified_stage(stage,stage/split,tarpath,row["sha256"])
    done=sum(s["parents"] for s in state)
    start=state[-1]["next_candidate"] if state else 0
    train="train" in a.split
    per_parent=6_599_210 if train else (18_750_477 if "fixation" in a.split else 21_375_553)
    if shutil.disk_usage(root).free-RESERVE<per_parent*(count-done+min(a.batch,count-done)):
        raise OSError("Not enough free disk for projected split plus staging and reserve")
    started=time.monotonic();initial=done
    while done<count:
        n=min(a.batch,count-done)
        if shutil.disk_usage(root).free<RESERVE+2*n*per_parent:raise OSError("Paused at staging reserve")
        stage=root/f"stage_{len(state):04d}"
        split="train" if train else "test"
        batch=stage/split
        if stage.exists() and not batch.is_dir():
            stage.rename(root/(stage.name+".interrupted_"+uuid.uuid4().hex[:8]))
        if not batch.exists():
            cmd=[str(BLENDER),"-b","--factory-startup","--python-exit-code","1","-P",str(ROOT/"generator/generate.py"),"--",
                 "--out",str(stage),"--split",split,"--record-split",a.split,"--split-id",str(split_id),
                 "--candidate-start",str(start),"--seed",str(MASTER),"--scenes",str(n),"--frames",str(10 if train else 16),
                 "--camera-mode","fixation" if "fixation" in a.split else "isotropic"]
            for attempt in range(2):
                with (root/"blender.log").open("a") as f:
                    rc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode
                if rc==0:break
                log(root/"failures.jsonl",dict(candidate_start=start,code=rc,attempt=attempt+1))
                if attempt or (stage/split).with_suffix(".partial").joinpath("failed_parents.jsonl").exists():
                    raise RuntimeError("Blender failed; inspect diagnostics")
                if stage.exists():stage.rename(root/(stage.name+".failed_"+uuid.uuid4().hex[:8]))
        with (batch/"placement_candidates.csv").open() as f:rows=list(csv.DictReader(f))
        tarpath=root/f"{a.split}_{len(state):04d}.tar"
        digest,actual=archive(batch,tarpath,a.split)
        if actual!=n:raise ValueError("Wrong parent count")
        start=int(rows[-1]["index"])+1
        state.append(dict(tar=tarpath.name,sha256=digest,parents=n,next_candidate=start,bytes=tarpath.stat().st_size))
        write_json(manifest,state)
        done+=actual
        reclaim_verified_stage(stage,batch,tarpath,digest)
        rate=(done-initial)/(time.monotonic()-started)
        row=dict(split=a.split,complete=done,total=count,parents_per_hour=rate*3600,eta_hours=(count-done)/rate/3600,
                 GB=sum(r["bytes"] for r in state)/1e9)
        log(root/"progress.jsonl",row);print(json.dumps(row),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("split",choices=SPLITS);ap.add_argument("--out",type=Path,required=True);ap.add_argument("--batch",type=int,default=10)
    args=ap.parse_args()
    if not 1<=args.batch<=50:ap.error("batch must be between 1 and 50")
    # Windows releases the advisory lock automatically on process exit.
    import msvcrt
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/(args.split+".lock")).open("a+b") as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        run(args)
