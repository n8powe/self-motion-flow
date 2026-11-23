"""Audit frame-zero clutter, accepted count distributions and selection by parent."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np

def quant(x):
    return np.percentile(x,[10,50,90]).tolist() if len(x) else []

def stats(rows):
    ok=[r for r in rows if int(r["accepted"])]
    pos=[r for r in ok if int(r["requested"])>0]
    nonzero=[r for r in rows if int(r["requested"])>0]
    def counts(group,key):return np.array([int(r[key]) for r in group])
    def frac(group):return np.array([float(r["visible_fraction"]) for r in group if r["visible_fraction"]!=""])
    def sizes(key):
        return {str(v):int(n) for v,n in sorted(Counter(counts(ok,key)).items())}
    req,real=counts(ok,"requested"),counts(ok,"after_overlap")
    ks=max(abs(np.mean(req<=v)-np.mean(real<=v)) for v in set(req)|set(real)) if ok else None
    def room_bin(r):
        if r["world"]=="open_floor":return "open_floor"
        area=float(r["room_area"])
        return "<100" if area<100 else "100-400" if area<400 else ">=400"
    groups={}
    for field,grouping in [("requested",lambda r:r["requested"]),("room_area_m2",room_bin),
                           ("area_by_requested",lambda r:f'{room_bin(r)} / {r["requested"]}')]:
        groups[field]={}
        for value in sorted({grouping(r) for r in rows}):
            subset=[r for r in rows if grouping(r)==value]
            groups[field][value]=dict(candidates=len(subset),accepted=sum(int(r["accepted"]) for r in subset))
            groups[field][value]["acceptance"]=groups[field][value]["accepted"]/len(subset)
    return dict(n=len(rows),accepted=len(ok),acceptance=len(ok)/len(rows),requested_zero_share=float(np.mean(req==0)) if ok else None,
                requested_total=int(counts(rows,"requested").sum()),after_near_total=int(counts(rows,"after_near").sum()),
                accepted_realized_total=int(real.sum()),predecision_positive_request_zero_visible=float(np.mean(frac(nonzero)==0)) if len(frac(nonzero)) else None,
                visible_all_accepted_p10_median_p90=quant(frac(ok)),
                visible_positive_request_p10_median_p90=quant(frac(pos)),
                positive_request_accepted=len(pos),requested_counts=sizes("requested"),realized_counts=sizes("after_overlap"),
                count_transitions={f"{a}->{b}":n for (a,b),n in sorted(Counter(zip(req,real)).items())},
                count_KS=float(ks) if ok else None,rejections=dict(Counter(r["reason"] for r in rows if not int(r["accepted"]))),
                acceptance_by=groups)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("candidates",type=Path,nargs="+",help="Candidate audit CSVs including rejected parents")
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    rows=[]
    for p in a.candidates:
        if p.is_dir():p=p/"placement_candidates.csv"
        with p.open() as f:rows+=list(csv.DictReader(f))
    keys={(r["version"],r["index"]) for r in rows}
    if len(keys)!=len(rows):raise ValueError("Duplicate candidate in census")
    result={v:stats([r for r in rows if r["version"]==v]) for v in sorted({r["version"] for r in rows})}
    a.out.write_text(json.dumps(result,indent=2))

if __name__=="__main__":main()
