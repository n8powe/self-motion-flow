"""Regression: identical candidate gives identical scene and IDs despite other Blender state."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"generator"))
from placement import repair, build, visible, clearance
from renderer import collider
from worlds import make_scene
from trajectories import extend_scene
from mathutils import Vector

def run(seed,index):
    trace={}
    s=make_scene(seed,"test",index,16,placement_trace=trace)
    a=SimpleNamespace(camera_mode="isotropic",fps=90,flow_steps=[1,3,9],target_spin_deg_s=None)
    s["target_spin_deg_s"]=extend_scene(s,a)
    assert not repair(s,trace["requested"],["stationary","translating","rotating"],.7)
    walls,objects,target=build(s)
    fraction,_=visible(s,walls+objects+[target])
    assert fraction==s["visible_clutter_fraction"]
    path=np.array([p["C"] for p in s["camera_poses"]])
    assert all(not clearance(collider(o),path) for o in objects)
    assert len(objects)+s["drops"]==s["requested_parameters"]["clutter_count"]
    assert len(objects)==len(s["instance_mapping"])-2
    assert all(e["tries"]<=21 for e in s["placement_events"])
    return s
s=run(858455789,1)
assert 0<s["visible_clutter_fraction"]<1
assert s==run(858455789,1)
assert run(2297089428,499)["visible_clutter_fraction"]==0
print("PASS deterministic repaired scene, clearance, controls, retry bounds and rebuilt instance map")
