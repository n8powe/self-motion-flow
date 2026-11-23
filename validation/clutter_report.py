"""Assemble census evidence; weigh the deliberately balanced size sample by BVH stratum frequencies."""
import argparse
import csv
import gzip
import json
import shutil
from collections import Counter
from pathlib import Path
import numpy as np
from audit import stats
from compact_design import measure

def read(path):
    with path.open() as f:return list(csv.DictReader(f))

def write_rows(path,rows):
    opener=gzip.open if path.suffix==".gz" else open
    with opener(path,"wt",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)

def bin_id(v):
    return 0 if v==0 else 1 if v<=.1 else 2 if v<=.25 else 3

def main(args):
    out=args.out;out.mkdir(exist_ok=True,parents=True)
    rows=[]
    for prefix in ["old","named","weight"]:
        for p in sorted(args.census.glob(prefix+"*.csv")):
            for r in read(p):
                if not int(r["accepted"]) and r["version"] in ("fixed","train_weight","fixation_weight"):
                    r.update(after_overlap=0,visible_fraction="")
                rows.append(r)
    assert len({(r["version"],r["index"]) for r in rows})==len(rows)
    write_rows(out/"candidate_rows.csv.gz",rows)
    splits={k:[r for r in rows if r["version"]==k] for k in {r["version"] for r in rows}}
    census={k:stats(v) for k,v in splits.items()}
    (out/"census.json").write_text(json.dumps(census,indent=2))
    framing=[r for p in sorted(args.census.glob("frustum*.csv")) for r in read(p)]
    assert len(framing)==2000
    write_rows(out/"frustum_rows.csv.gz",framing)
    sums={k:sum(int(r[k]) for r in framing) for k in framing[0] if k!="index"}
    (out/"framing.json").write_text(json.dumps(sums,indent=2))
    if args.renders is None:return
    metrics=[]
    skipped=[]
    placements=Counter()
    drop_reasons=Counter()
    for p in sorted(args.renders.glob("*/*/*/scene.json")):
        if not p.with_name("complete.json").exists():
            skipped.append(str(p.parent));continue
        r=measure(p.with_name("complete.json"))
        s=json.loads(p.read_text())
        for event in s["placement_events"]:
            branch="view" if event["aimed"] else "room"
            placements[(branch,event["dropped"])]+=1
            if event["dropped"]:drop_reasons[event["reason"]]+=1
        r.update(frame0_fraction64=s["visible_clutter_fraction"],stratum=bin_id(s["visible_clutter_fraction"]),
                 group=p.parents[2].name)
        with np.load(p.parent/"cond_stationary.npz") as field:
            ids=field["instance"][0]
            r["frame0_fraction_native"]=float(((ids>0)&(ids<255)).mean())
            r["target_visible_at_start"]=bool((ids==0).any())
            depth=field["depth"][0]
            for quantile in [10,50,90]:
                r[f"depth_q{quantile}_m"]=float(np.percentile(depth,quantile))
            r["depth_q90_q10_ratio"]=r["depth_q90_m"]/r["depth_q10_m"]
            log_z=np.log(depth)
            edges=(np.count_nonzero(np.abs(np.diff(log_z,axis=0))>np.log(1.1))+
                   np.count_nonzero(np.abs(np.diff(log_z,axis=1))>np.log(1.1)))
            r["depth_edge_fraction"]=edges/(2*depth.size-sum(depth.shape))
        metrics.append(r)
    write_rows(out/"stratified_parents.csv",metrics)
    groups={}
    for group,source in [("test","fixed"),("fixation","fixation_weight"),("train","train_weight")]:
        fits=[r for r in splits[source] if int(r["accepted"])]
        freq=np.bincount([bin_id(float(r["visible_fraction"])) for r in fits],minlength=4)/len(fits)
        sample=[r for r in metrics if r["group"]==group]
        counts=np.bincount([r["stratum"] for r in sample],minlength=4)
        if not all(counts==5):raise ValueError(f"{group}: {counts}")
        ordered=sorted(sample,key=lambda r:r["total_bytes"])
        weights=np.cumsum([freq[r["stratum"]]/counts[r["stratum"]] for r in ordered])
        q=[ordered[np.searchsorted(weights,x)]["total_bytes"] for x in [.5,.9]]
        groups[group]=dict(accepted_census=len(fits),stratum_frequencies=freq.tolist(),render_counts=counts.tolist(),weighted_parent_size_p50_p90=q)
    projections={}
    sizes={k:np.array(v["weighted_parent_size_p50_p90"]) for k,v in groups.items()}
    for k,(a,b,c) in dict(test_matched=(1000,0,0),fixation_test_matched=(0,500,0),val_matched=(200,0,0),train_matched=(0,0,10000),
            benchmark=(1200,500,0),core=(1200,500,10000),mini=(50,10,300)).items():
        projections[k]=((a*sizes["test"]+b*sizes["fixation"]+c*sizes["train"])/1e9).tolist()
    summary=dict(groups=groups,GB_median_p90=projections,incomplete_diagnostic_attempts=skipped)
    for dtype in ["float32","float16"]:
        summary[dtype]=dict(passed=sum(r[dtype+"_pass"] for r in metrics),parents=len(metrics),maximum_px=max(r[dtype+"_max_px"] for r in metrics),
            worst_field_p999_px=max(r[dtype+"_worst_p999_px"] for r in metrics),valid_disagreements=sum(r[dtype+"_valid_diff"] for r in metrics))
    summary["placement_branch"]={b:dict(kept=placements[b,False],dropped=placements[b,True]) for b in ("view","room")}
    summary["last_drop_reason"]=dict(drop_reasons)
    summary["free_GB_after_15GB_reserve"]=shutil.disk_usage(args.renders).free/1e9-15
    summary["target_invisible_at_start"]=sum(not r["target_visible_at_start"] for r in metrics)
    summary["target_invisible_by_stratum"]={i:sum(not r["target_visible_at_start"] for r in metrics if r["stratum"]==i) for i in range(4)}
    summary["frame0_depth_by_stratum"]={i:{k:float(np.median([r[k] for r in metrics if r["stratum"]==i])) for k in
        ["depth_q10_m","depth_q50_m","depth_q90_m","depth_q90_q10_ratio","depth_edge_fraction"]} for i in range(4)}
    summary["caps_GB"]={"core":120,"benchmark":40,"mini":5}
    summary["strata"]={i:dict(median_bytes_per_frame_condition={key:float(np.median([r[key] for r in metrics if r["stratum"]==i])) for key in metrics[0] if key.endswith("per_frame_condition")}) for i in range(4)}
    (out/"stratified_summary.json").write_text(json.dumps(summary,indent=2))

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("census",type=Path);ap.add_argument("out",type=Path);ap.add_argument("--renders",type=Path)
    main(ap.parse_args())
