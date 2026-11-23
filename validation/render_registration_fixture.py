"""Controlled Blender fixture for the phase-one registration tests."""
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "generator"))
from renderer import render_scene
from worlds import configure, make_scene

out = Path(sys.argv[-1])
for label, version, size in [('legacy', 'v1', 128), ('attached', 'v2', 128), ('native', 'v2', 256)]:
    s = make_scene(721, 'test', 1, 3 if version=='v1' else 4)
    s.update(camera_R0=np.eye(3).tolist(), camera_C0=[0, 0, 4],
             translation_per_frame=[0.005, 0, 0], rotation_per_frame=[0, 0, 0],
             diverse_objects=[], boxes=[dict(center=[0, 0, -0.1], size=[20, 20, 0.2])],
             target=dict(center=[0, 0, 2], size=[1, 0.8, 0.4]),
             target_rotation=[0, 0, 0.2], object_translation_per_frame=[0.08, 0, 0])
    conditions = ['absent', 'static', 'moving']
    if version == 'v2':
        conditions.append('rotating')
    configure(s, version, size, True, 360 if version == 'v2' else 0, conditions)
    if version == "v2": s["flow_steps"] = [1, 3]
    dest = out / label
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'scene.json').write_text(json.dumps(s))
    render_scene(s, dest, conditions)


