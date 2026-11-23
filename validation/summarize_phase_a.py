"""Summarize Phase A smoke runs without retaining per-pixel arrays in memory."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from PIL import Image

def compare(folder, conditions):
    ref=np.asarray(Image.open(folder/conditions[0]/"0000.png").convert("RGB"), dtype=int)
    diffs={}
    for c in conditions[1:]:
        d=abs(ref-np.asarray(Image.open(folder/c/"0000.png").convert("RGB"),dtype=int))
        diffs[c]=dict(changed_pixels=int(d.any(2).sum()), pixels=int(d.shape[0]*d.shape[1]), max_code=int(d.max()))
    return diffs

def summarize(root):
    report={}
    for complete in sorted(root.glob("verified_*/test/*/complete.json")):
        parent=complete.parent
        s=json.loads((parent/"scene.json").read_text())
        c=json.loads(complete.read_text())
        total=sum(p.stat().st_size for p in parent.parent.rglob("*") if p.is_file())
        reasons=Counter()
        for r in parent.parent.glob("*/rejected.json"):
            reason=json.loads(r.read_text())["reason"]
            reasons[reason["reason"] if isinstance(reason,dict) else reason]+=1
        inst=set()
        for npz in parent.glob("*/*_reference.npz"):
            with np.load(npz) as data:
                assert data["instance"].dtype==np.int16
                np.testing.assert_array_equal(data["instance"]==0,data["occupancy"])
                inst.update(map(int,np.unique(data["instance"])))
                t=int(npz.name[:4])
                for k in s["flow_steps"]:
                    for stem in ["flow","valid","occluded"]:
                        assert (f"{stem}_k{k}" in data)==(t+k<s["frames"])
        report[s["camera_mode"]]=dict(parent=s["id"],frames=s["frames"],conditions=c["conditions"],steps=s["flow_steps"],
                  timing_seconds=c["timing"],wall_seconds=c["wall_seconds"],split_bytes=total,
                  frame0=compare(parent,["stationary","translating","rotating"]),
                  visible_instances=sorted(inst), first_rejections=dict(reasons))
    if "isotropic" in report:
        row=report["isotropic"]
        report["illustrative_200_parents"]=dict(hours=200*row["wall_seconds"]/3600,
                                              GB=200*row["split_bytes"]/1e9)
    return report

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--independent-renders",type=Path,nargs="*")
    args=parser.parse_args()
    report=summarize(args.root)
    for path in args.independent_renders or []:
        report[path.parent.name+"_independent_material_test"]={label:compare(path/label,["static","moving","rotating"]) for label in ["attached","native"]}
    print(json.dumps(report,indent=2))
