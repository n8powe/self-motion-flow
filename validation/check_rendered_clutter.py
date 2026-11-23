"""Render one compact parent and test which ID lies on the known clutter ray."""
import sys
from pathlib import Path
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"generator"))
from worlds import make_scene,configure
from renderer import render_scene

s=make_scene(721,"test",1,2)
s.update(camera_C0=[0,0,4],camera_R0=np.eye(3).tolist(),translation_per_frame=[.005,0,0],
         rotation_per_frame=[0,0,0],camera_poses=[dict(C=[i*.005,0,4],R=np.eye(3).tolist()) for i in range(2)],
         target=dict(center=[.75,0,2],size=[.4,.4,.4]),target_rotation=[0,0,0],fps=90,flow_steps=[1],
         boxes=[dict(center=[0,0,-.1],size=[20,20,.2])],
         diverse_objects=[dict(center=[-.75,0,2],size=[.5,.5,.5],rotation=[0,0,0],family="blob",seed=12)])
configure(s,"v2",256,True,0,["stationary"],dict(storage="compact-v2",spin_override=0))
out=Path(sys.argv[-1]).resolve()
out.mkdir()
(out/"scene.json").write_text(json.dumps(s))
render_scene(s,out,["stationary"])
with np.load(out/"cond_stationary.npz") as data:
    ids=data["instance"][0]
    # Analytic pinhole centre at (127.5,127.5), f=128; ±0.75 m at axial Z=2 m.
    observed=ids[128,[80,176,128]].tolist()
    assert observed==[1,0,255]
    print("Independent centre rays [clutter,target,floor]:",observed,"clutter pixels",int((ids==1).sum()))
