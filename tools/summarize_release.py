"""Summarize verified release shards using one record per retained parent."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import json
import tarfile

import numpy as np

from run_split import SPLITS,file_hash


def summarize(root,output,requested):
    output.mkdir(exist_ok=True,parents=True)
    summaries={};seen=set()
    for split in requested:
        folder=root/split
        shards=json.loads((folder/"shards.json").read_text())
        counts=Counter(); requested_counts=[];actual=[];coverage=[];maxima=[];quantiles=[]
        reasons=Counter();indices=set();candidates=0;shard_bytes=0
        for shard in shards:
            archive=folder/shard["tar"]
            if file_hash(archive)!=shard["sha256"]:raise ValueError(f"Bad shard {archive}")
            shard_bytes+=archive.stat().st_size
            with tarfile.open(archive) as tf:
                candidate_rows=list(csv.DictReader(line.decode() for line in tf.extractfile("placement_candidates.csv")))
                candidates+=len(candidate_rows)
                reasons.update(r["reason"] for r in candidate_rows if not int(r["accepted"]))
                for name in tf.getnames():
                    if not name.endswith("/scene.json"):continue
                    s=json.load(tf.extractfile(name))
                    c=json.load(tf.extractfile(name.replace("/scene.json","/complete.json")))
                    si=(s["master_seed"],s["split_id"],s["candidate_index"])
                    if si in indices or s["seed"] in seen:raise ValueError(f"Seed reuse {s['id']}")
                    indices.add(si);seen.add(s["seed"])
                    if s["split"]!=split or not c["self_check_passed"]:raise ValueError("Incorrect parent")
                    counts["parents"]+=1
                    counts["condition_clips"]+=len(s["conditions"])
                    counts["rgb_frames"]+=len(s["conditions"])*s["frames"]
                    for k in s["flow_steps"]:
                        counts[f"fields_k{k}"]+=len(s["conditions"])*max(0,s["frames"]-k)
                    requested_counts.append(s["requested_parameters"]["clutter_count"])
                    actual.append(s["realized_parameters"]["clutter_count"])
                    coverage.append(s["visible_clutter_fraction"])
                    maxima.append(c["pooled_flow_error"]["max_px"])
                    quantiles.append(c["pooled_flow_error"]["p999_px"])
        want=SPLITS[split][1]
        if counts["parents"]!=want:raise ValueError(f"{split}: {counts['parents']}/{want}")
        a=np.array(requested_counts);b=np.array(actual)
        summaries[split]=dict(**counts,verified_bytes=shard_bytes,candidates=candidates,rejections=dict(reasons),
                             placement_acceptance=len(a)/candidates,requested_zero=float(np.mean(a==0)),
                             count_KS=max(abs(np.mean(a<=x)-np.mean(b<=x)) for x in np.union1d(a,b)),
                             positive_request_coverage_p50_p90=np.percentile(np.array(coverage)[a>0],[50,90]).tolist(),
                             maximum_px=max(maxima),worst_parent_p999_px=max(quantiles))
    (output/"verified_split_counts.json").write_text(json.dumps(summaries,indent=2))
    return summaries


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("root",type=Path);ap.add_argument("out",type=Path)
    ap.add_argument("splits",nargs="+",choices=SPLITS)
    a=ap.parse_args()
    print(json.dumps(summarize(a.root,a.out,a.splits),indent=2))
