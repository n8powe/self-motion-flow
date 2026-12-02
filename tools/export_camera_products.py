"""Export independently usable RGB or RGB/axial-depth/forward-flow ZIP shards."""
import argparse,csv,hashlib,io,json,os,sys,tarfile,zipfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from smf.flow import derive_flow
def npy(a):
    buf=io.BytesIO();np.save(buf,a);return buf.getvalue()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("core",type=Path);ap.add_argument("out",type=Path)
    ap.add_argument("product",choices=["rgb","triplet100","triplet_all"])
    args=ap.parse_args();dest=args.out/args.product;dest.mkdir(exist_ok=True,parents=True)
    rows=[r for p in sorted((ROOT/"results/v2_visible_motion").glob("*/*.csv")) for r in csv.DictReader(p.open())]
    if args.product=="triplet100":
        chosen=set()
        for split,n in [("train_matched",70),("val_matched",10),("test_matched",10),("fixation_test_matched",10)]:
            ids={r["parent"] for r in rows if r["split"]==split}
            chosen.update(sorted(ids,key=lambda x:hashlib.sha256(("smf100-v1/"+x).encode()).digest())[:n])
        rows=[r for r in rows if r["parent"] in chosen]
    groups={}
    for r in rows:groups.setdefault(r["shard"],[]).append(r)
    for shard,group in sorted(groups.items()):
        archive=dest/(Path(shard).stem+".zip")
        if archive.exists():continue
        part=archive.with_suffix(".partial")
        with tarfile.open(args.core/shard) as tf, zipfile.ZipFile(part,"w",allowZip64=True) as z:
            for r in group:
                parent=r["parent"];cond=r["simulated_condition"];prefix=f"{parent}/{cond}/"
                for i in range(int(r["frames"])):
                    name=prefix+f"{i:04d}.png";z.writestr(name,tf.extractfile(name).read())
                if args.product=="rgb":continue
                s=json.load(tf.extractfile(parent+"/scene.json"))
                with np.load(io.BytesIO(tf.extractfile(r["fields_member"]).read())) as b:
                    depth=b["depth"];ids=b["instance"]
                    z.writestr(prefix+"depth_m.npy",npy(depth))
                    z.writestr(prefix+"instance.npy",npy(ids),compress_type=zipfile.ZIP_DEFLATED,compresslevel=1)
                    for k in s["flow_steps"]:
                        flows=[]; masks=[]
                        for t,packed in enumerate(b[f"occluded_k{k}"]):
                            occ=np.unpackbits(packed,count=depth[t].size).reshape(depth[t].shape).astype(bool)
                            flow,valid=derive_flow(depth[t],ids[t],s,cond,t,k,occluded=occ)
                            key=f"reference_valid_k{k}_t{t}"
                            if key in b:valid=np.unpackbits(b[key],count=valid.size).reshape(valid.shape).astype(bool)
                            flows.append(flow.astype("f"));masks.append(valid)
                        z.writestr(prefix+f"flow_k{k}.npy",npy(np.stack(flows)))
                        z.writestr(prefix+f"valid_k{k}.npy",npy(np.stack(masks)),compress_type=zipfile.ZIP_DEFLATED,compresslevel=1)
        with zipfile.ZipFile(part) as check:
            if check.testzip() is not None:raise ValueError(part)
        os.replace(part,archive)
    manifest=dest/"clips.csv"
    with manifest.open("w",newline="") as f:
        w=csv.DictWriter(f,["split","parent","scene_label","simulated_condition","visible_frames","frames","archive","prefix"]);w.writeheader()
        for r in rows:w.writerow({**{k:r[k] for k in w.fieldnames[:6]},"archive":Path(r["shard"]).stem+".zip","prefix":r["rgb_prefix"]})
    print(args.product,len(rows),sum(int(r["frames"]) for r in rows),flush=True)
if __name__=="__main__":main()
