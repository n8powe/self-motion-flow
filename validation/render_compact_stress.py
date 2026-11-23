"""Deliberate dense-room challenge, supplementary to the randomly drawn size sample."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"generator"))
from renderer import render_scene
from worlds import configure, make_scene
from trajectories import extend_scene

root=Path(sys.argv[-1]).resolve()
root.mkdir(parents=True,exist_ok=False)
s=make_scene(41931,"test",1,16)
s.update(camera_R0=[[1,0,0],[0,0,-1],[0,1,0]],camera_C0=[0,0,2.5],
         room_dimensions=[16,16,7],world_type="room",
         target=dict(center=[0,1.6,2.5],size=[.32,.32,.32]))
s["boxes"]=[dict(center=c,size=d) for c,d in [
    ([0,0,-.1],[16,16,.2]),([0,0,7.1],[16,16,.2]),
    ([-8.1,0,3.5],[.2,16,7]),([8.1,0,3.5],[.2,16,7]),
    ([0,-8.1,3.5],[16,.2,7]),([0,8.1,3.5],[16,.2,7])]]
s["diverse_objects"]=[dict(center=[x,4.,z],size=[1,1,1],rotation=[0,0,0],
                            seed=711+i,family="jagged")
                      for i,(x,z) in enumerate((x,z) for x in [-3,-1.5,0,1.5,3] for z in [1.1,2.6,4.1])]
args=SimpleNamespace(fps=90,camera_mode="isotropic",flow_steps=[1,3,9],target_spin_deg_s=179)
spin=extend_scene(s,args)
s["object_translation_per_frame"]=[4.9/90,0,0]
s.update(target_speed_m_s=4.9,target_camera_speed_ratio=4.9/s["camera_speed_m_s"])
conds=["absent","stationary","translating","rotating"]
configure(s,"v2",256,True,spin,conds,dict(storage="compact-v2",precision_trial=True,spin_override=179))
(root/"scene.json").write_text(json.dumps(s))
render_scene(s,root,conds)
assert (root/"complete.json").exists()
