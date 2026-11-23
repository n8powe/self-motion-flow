"""Diagnostic only: first five passing parents per mode and frame-zero density stratum."""
import sys,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"generator"))
from worlds import make_scene, configure
from trajectories import extend_scene
from placement import repair
from renderer import render_scene
from compact import json_write

def stratum(f):
    return 0 if f==0 else (1 if f<=.1 else (2 if f<=.25 else 3))

def run(root,group):
    mode="fixation" if group=="fixation" else "isotropic"
    split="train" if group=="train" else "test"
    conditions=["stationary","translating"] if split=="train" else ["absent","stationary","translating","rotating"]
    a=SimpleNamespace(camera_mode=mode,fps=90,flow_steps=[1,3,9],target_spin_deg_s=None,
                      fixation_eccentricity=[5,35],fixation_min_distance=.5)
    dest=root/group/split
    dest.mkdir(parents=True,exist_ok=True)
    counts=[0]*4
    for i in range(4000):
        seed=int(np.random.SeedSequence([5112302,["test","fixation","train"].index(group),i]).generate_state(1)[0])
        trace={}
        s=make_scene(seed,split,i,10 if split=="train" else 16,placement_trace=trace)
        spin=extend_scene(s,a)
        s.update(generator_version="v2",target_spin_deg_s=spin)
        reason=repair(s,trace["requested"],conditions,.7)
        if reason:continue
        bin_id=stratum(s["visible_clutter_fraction"])
        if counts[bin_id]>=5:continue
        configure(s,"v2",256,True,s["target_spin_deg_s"],conditions,dict(storage="compact-v2",precision_trial=True,
                  spin_override=None,p_view=.7,placement_policy="view-aware-v1",camera_mode=mode,frames=s["frames"],fps=90,flow_steps=a.flow_steps))
        parent=dest/s["id"]
        if not parent.exists():
            parent.mkdir()
            json_write(parent/"scene.json",s)
            render_scene(s,parent,conditions)
        if not (parent/"complete.json").exists():
            print("INCOMPLETE",parent.name,flush=True)
            continue
        counts[bin_id]+=1
        print("STRATA",group,counts,flush=True)
        if counts==[5]*4:return
    raise RuntimeError(f"Not enough parents for {counts}")

if __name__=="__main__":
    root=Path(sys.argv[-1]).resolve()
    for group in ["test","fixation","train"]:run(root,group)
