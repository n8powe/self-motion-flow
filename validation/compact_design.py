"""Report precision and stored bytes by parent; project compact splits in decimal GB."""
import argparse
import csv
import json
import shutil
from pathlib import Path
import zipfile

import numpy as np


def measure(path):
    parent=path.parent
    s=json.loads((parent/"scene.json").read_text())
    checks=json.loads(path.read_text())["checks"]
    row=dict(parent=s["id"],mode=s["camera_mode"],split=s["split"],world=s["world_type"],
             clutter_count=len(s["diverse_objects"]),conditions=len(checks),frames=s["frames"],
             target_m_s=s["target_speed_m_s"],spin_deg_s=s["target_spin_deg_s"],
             initial_target_distance_m=np.linalg.norm(np.asarray(s["target"]["center"])-s["camera_C0"]))
    for dtype in ("float16","float32"):
        stats=[region[dtype] for region in checks.values()]
        row[dtype+"_max_px"]=max(x["max_px"] for x in stats)
        row[dtype+"_worst_p999_px"]=max(x["worst_field_p999_px"] for x in stats)
        row[dtype+"_valid_diff"]=sum(x["valid_disagreements"] for x in stats)
        row[dtype+"_pass"]=(row[dtype+"_max_px"]<=1e-3 and row[dtype+"_worst_p999_px"]<=1e-4 and row[dtype+"_valid_diff"]==0)
    items={key:0 for key in ["png","depth","instance","masks","scene","geometry","overhead"]}
    items["scene"]=(parent/"scene.json").stat().st_size
    items["geometry"]=(parent/"geometry.npz").stat().st_size if (parent/"geometry.npz").exists() else 0
    items["png"]=sum(x.stat().st_size for x in parent.glob("*/*.png"))
    visible=[]
    for z in parent.glob("cond_*.npz"):
        with zipfile.ZipFile(z) as f:
            for member in f.infolist():
                key=member.filename.split(".")[0]
                bucket=key if key in ("depth","instance") else "masks"
                items[bucket]+=member.compress_size
        with np.load(z) as a:
            instance=a["instance"]
            visible.append(((instance>0)&(instance<255)).mean())
    size=sum(x.stat().st_size for x in parent.rglob("*") if x.is_file())
    items["overhead"]=size-sum(items.values())
    row.update(total_bytes=size,visible_fraction=float(np.mean(visible)))
    for key,v in items.items():
        row[key+"_bytes"]=v
        row[key+"_bytes_per_frame_condition"]=v/(len(checks)*s["frames"])
    return row


def main(root,out):
    rows=[measure(path) for path in sorted(root.glob("*/*/*/complete.json")) if not path.parent.name.startswith("staging")]
    if not rows:raise ValueError("No completed parents")
    out.mkdir(parents=True,exist_ok=True)
    with (out/"parents.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    reports={}
    for name,classifier in [("none",lambda x:x==0),("positive_below_10pct",lambda x:0<x<.1),("at_least_10pct",lambda x:x>=.1)]:
        group=[r for r in rows if classifier(r["visible_fraction"])]
        reports[name]=dict(parents=len(group), bytes_per_frame_condition={
            k:float(np.median([r[k] for r in group])) for k in rows[0] if k.endswith("per_frame_condition") and group})
    quant={}
    for key in ["test","fixation","train"]:
        g=[r["total_bytes"] for r in rows if ("fixation" if r["mode"]=="fixation" else r["split"])==key]
        if g:quant[key]=np.percentile(g,[50,90])
    sizes={}
    if len(quant)==3:
        for key,counts in dict(test_matched=(1000,0,0),fixation_test_matched=(0,500,0),val_matched=(200,0,0),train_matched=(0,0,10000),core=(1200,500,10000),benchmark=(1200,500,0),mini=(50,10,300)).items():
            sizes[key]=(sum(n*quant[group] for n,group in zip(counts,["test","fixation","train"]))/1e9).tolist()
    free=shutil.disk_usage(root).free/1e9
    caps=dict(core=120,benchmark=40,mini=5)
    cap_checks={key:dict(cap_GB=limit,median_within=sizes[key][0]<=limit,p90_within=sizes[key][1]<=limit)
                for key,limit in caps.items() if key in sizes}
    summary=dict(free_GB=free,current_budget_GB=free-15,cap_checks=cap_checks,parents=len(rows),worlds=sorted({r["world"] for r in rows}),density=reports,projection_GB_median_p90=sizes)
    for d in ["float16","float32"]:
        summary[d]=dict(passed=sum(r[d+"_pass"] for r in rows),max_px=max(r[d+"_max_px"] for r in rows),
                        worst_field_p999_px=max(r[d+"_worst_p999_px"] for r in rows),
                        validity_disagreements=sum(r[d+"_valid_diff"] for r in rows))
    (out/"summary.json").write_text(json.dumps(summary,indent=2))

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path);ap.add_argument("out",type=Path)
    a=ap.parse_args();main(a.root,a.out)
