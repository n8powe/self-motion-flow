import json
import os
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import zipfile

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"generator"))
from worlds import make_scene, pose, project
from trajectories import extend_scene


def extend(mode, fps):
    s = make_scene(123,"test",1,16)
    args = SimpleNamespace(camera_mode=mode,fps=fps,flow_steps=[1,3,9],target_spin_deg_s=None,
        fixation_eccentricity=[20,35], fixation_min_distance=.1, walk_speed=[.8,2], kappa=3.,gaze_pitch=-10)
    spin = extend_scene(s,args)
    assert 10 <= abs(spin) <= 180 and .1 <= s["target_speed_m_s"] <= 5
    return s


@pytest.mark.parametrize("mode", ["isotropic","fixation","locomotion"])
def test_paths(mode):
    s = extend(mode,90)
    slower = extend(mode,45)
    np.testing.assert_allclose(pose(s,8)[1],pose(slower,4)[1],atol=1e-12)
    fallback = s.copy()
    fallback.pop("camera_poses")
    for t in range(s["frames"]):
        R,C = pose(s,t)
        if mode == "fixation":
            uv, z = project(s,np.array(s["fixation_point"]),t,256)
            np.testing.assert_allclose(uv,127.5,atol=1e-6)
            assert z>0
        else:
            np.testing.assert_allclose(R,pose(fallback,t)[0],atol=1e-12,rtol=0)
            np.testing.assert_allclose(C,pose(fallback,t)[1],atol=1e-12,rtol=0)
        np.testing.assert_allclose(R@ s["headings"][t]["unit"],np.array(s["camera_velocity_m_s"])/s["camera_speed_m_s"],atol=1e-12)


def test_collision_meshes():
    subprocess.run([os.environ.get("BLENDER","blender"),"-b","--factory-startup","--python-exit-code","1","-P",
                    str(Path(__file__).with_name("check_placement.py"))],check=True)


def test_archive():
    archive=os.environ.get("V1_ARCHIVE")
    if not archive:
        pytest.skip("Internal archive is required for provenance test")
    with zipfile.ZipFile(archive) as z:
        name=next(n for n in z.namelist() if n.endswith("DATA/scenes/train.jsonl"))
        with z.open(name) as f:
            for _ in range(20):
                s=json.loads(next(f))
                a=make_scene(s["seed"],s["split"],int(s["id"].split("_")[-1]),s["frames"])
                for key in ["translation_per_frame","rotation_per_frame","object_translation_per_frame"]:
                    assert np.array(s[key],dtype="<f8").tobytes()==np.array(a[key],dtype="<f8").tobytes()
    print("20 archived parents: all three per-frame vectors bit-identical")
