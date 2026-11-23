"""Paired candidate BVH census, render-free. Run with Blender -P ... -- OUT START END MODE."""
import csv
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"generator"))
from placement import build,visible,old_accept
from trajectories import extend_scene
from worlds import make_scene

def candidate(i, version):
    seed=int(np.random.SeedSequence([5112301,2,i]).generate_state(1)[0])
    trace={}
    is_train=version=="train_weight"
    s=make_scene(seed,"train" if is_train else "test",i,10 if is_train else 16,placement_trace=trace)
    count=len(s["diverse_objects"])
    if version!="v1":
        a=SimpleNamespace(camera_mode="fixation" if version=="fixation_weight" else "isotropic",fps=90,flow_steps=[1,3,9],target_spin_deg_s=None,fixation_eccentricity=[5,35],fixation_min_distance=.5)
        s.update(generator_version="v2",target_spin_deg_s=extend_scene(s,a))
    conditions=["absent","stationary","translating"]+([] if version=="v1" else ["rotating"])
    if is_train: conditions=["stationary","translating"]
    if version in ("fixed","train_weight","fixation_weight"):
        from placement import repair
        reason=repair(s,trace["requested"],conditions,.7)
        fraction=s.get("visible_clutter_fraction",0)
    else:
        walls,clutter,target=build(s)
        fraction,_=visible(s,walls+clutter+[target])
        reason=old_accept(s,walls,clutter,target,conditions)
    return dict(index=i,seed=seed,version=version,world=s["world_type"],room_area=s["room_dimensions"][0]*s["room_dimensions"][1],
                requested=trace["requested"],after_near=count,after_overlap=0 if reason and (version in ("fixed","train_weight","fixation_weight") or (version=="old_v2" and not reason.startswith("camera-"))) else len(s["diverse_objects"]),
                accepted=int(not reason),reason=reason,visible_fraction=fraction)

if __name__=="__main__":
    out,start,end,mode=sys.argv[sys.argv.index("--")+1:]
    with Path(out).open("x",newline="") as f:
        for i in range(int(start),int(end)):
            for v in mode.split(","):
                row=candidate(i,v)
                if f.tell()==0:
                    writer=csv.DictWriter(f,list(row))
                    writer.writeheader()
                writer.writerow(row)
            f.flush()
