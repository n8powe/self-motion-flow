"""Measure registration of rendered linear RGB against compact geometric flow."""
import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from smf.flow import derive_flow

SHIFTS=[(0,0),(-.5,0),(.5,0),(0,-.5),(0,.5),(-.25,-.25),(-.25,.25),(.25,-.25),(.25,.25)]


def linear_rgb(path):
    with Image.open(path) as image:
        s=np.asarray(image.convert("RGB"),dtype=np.float32)/255
    return np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4)


def interior(depth,jump):
    log=np.log(depth)
    edge=np.zeros(depth.shape,np.uint8)
    for axis in (0,1):
        delta=np.abs(np.diff(log,axis=axis))>np.log1p(jump)
        edge.swapaxes(0,axis)[:-1] |= delta.swapaxes(0,axis)
        edge.swapaxes(0,axis)[1:] |= delta.swapaxes(0,axis)
    return cv2.dilate(edge,np.ones((3,3),np.uint8))==0


def measure(parent,k,jump,first_only):
    scene=json.loads((parent/"scene.json").read_text())
    accum={}
    for cond in scene["conditions"]:
        with np.load(parent/f"cond_{cond}.npz") as fields:
            depth=fields["depth"]; inst=fields["instance"]; packed=fields[f"occluded_k{k}"]
            reference_masks={key:fields[key] for key in fields.files if key.startswith(f"reference_valid_k{k}_t")}
        frames=[linear_rgb(parent/cond/f"{i:04d}.png") for i in range(len(depth))]
        h,w=depth.shape[1:]
        grid=np.indices((h,w),dtype=np.float32)[::-1].transpose(1,2,0)
        for t in range(1 if first_only else len(depth)-k):
            occ=np.unpackbits(packed[t],count=h*w).reshape(h,w).astype(bool)
            flow,valid=derive_flow(depth[t],inst[t],scene,cond,t,k,occluded=occ)
            if f"reference_valid_k{k}_t{t}" in reference_masks:
                valid=np.unpackbits(reference_masks[f"reference_valid_k{k}_t{t}"],count=h*w).reshape(h,w).astype(bool)
            xy=np.ascontiguousarray(grid+flow,dtype=np.float32)
            keep=valid & interior(depth[t],jump) & ((xy>=1)&(xy<=np.array([w-2,h-2]))).all(2)
            keep[[0,-1],:]=False;keep[:,[0,-1]]=False
            masks=[("background",keep & (inst[t]!=0))]
            if cond!="absent":masks.append((cond,keep & (inst[t]==0)))
            for region,mask in masks:
                if not mask.any():continue
                a=accum.setdefault(region,np.zeros(len(SHIFTS)+2))
                a[-1]+=mask.sum()
                a[-2]+=np.abs(frames[t+k]-frames[t]).mean(2)[mask].sum(dtype=float)
            for i,shift in enumerate(SHIFTS):
                aligned=cv2.remap(frames[t+k],xy+np.array(shift,np.float32),None,cv2.INTER_LINEAR)
                err=np.abs(aligned-frames[t]).mean(2)
                for region,mask in masks:
                    if mask.any():accum[region][i]+=err[mask].sum(dtype=float)
    return accum


def fit(values):
    X=np.array([[1,x,y,x*x,x*y,y*y] for x,y in SHIFTS])
    _,a,b,c,d,e=np.linalg.lstsq(X,values,rcond=None)[0]
    H=np.array([[2*c,d],[d,2*e]])
    pos=np.linalg.solve(H,[-a,-b])
    return dict(dx=float(pos[0]),dy=float(pos[1]),distance_px=float(np.linalg.norm(pos)),positive_curvature=bool(np.min(np.linalg.eigvalsh(H))>0))


def run(args):
    args.out.mkdir(exist_ok=True,parents=True)
    parents=sorted(p.parent for p in args.root.rglob("complete.json"))
    if not parents:raise ValueError("No completed parents")
    totals={}
    with (args.out/"per_parent.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["parent","condition_region","k","pixels","zero_flow_mae",*[str(s) for s in SHIFTS]])
        for p in parents:
            for k in args.offsets:
                for r,a in measure(p,k,args.jump,args.first_only).items():
                    w.writerow([p.name,r,k,int(a[-1]),a[-2]/a[-1],*(a[:-2]/a[-1])])
                    totals.setdefault((k,r),[]).append(a)
    report=[]
    for (k,r),group in sorted(totals.items()):
        a=np.sum(group,axis=0)
        y=a[:-2]/a[-1]
        entry=dict(k=k,region=r,parents=len(group),pixels=int(a[-1]),best_shift=SHIFTS[int(y.argmin())],
                   zero_flow_mae=a[-2]/a[-1],geometric_mae=y[0],**fit(y))
        entry["within_005_px"]=entry["positive_curvature"] and entry["distance_px"]<.05
        parent_curve=np.mean([a[:-2]/a[-1] for a in group],axis=0)
        entry["parent_weighted_fit"]=fit(parent_curve)
        report.append(entry)
    (args.out/"registration.json").write_text(json.dumps(report,indent=2))
    return report


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path);ap.add_argument("out",type=Path)
    ap.add_argument("--offsets",nargs="+",type=int,default=[1,3,9]);ap.add_argument("--jump",type=float,default=.1)
    ap.add_argument("--first-only",action="store_true")
    run(ap.parse_args())
