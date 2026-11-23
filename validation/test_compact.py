"""Reference and recovery tests for compact parents (NumPy/Pillow runtime)."""
import json
import os
from pathlib import Path
import sys
import numpy as np
import pytest
from PIL import Image
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[1]/"generator")]
from compact import atomic, CompactCondition
from smf.flow import derive_flow, load_field

def plane():
    poses=[dict(R=np.eye(3).tolist(),C=[i*.125,0,0]) for i in range(4)]
    return dict(frames=4,camera_poses=poses,conditions=["stationary"],fps=90)

def test_plane_and_packed_loader(tmp_path):
    s=plane()
    z=np.full((7,7),2,dtype=np.float32)
    ids=np.full(z.shape,-1,np.int16)
    fields=[(None,z,ids,None)]*4
    bundle=CompactCondition(fields)
    for t in range(3):
        occ=np.zeros_like(z,dtype=bool)
        occ[3,3]=True
        flow,valid=derive_flow(z,bundle.instance[t],s,"stationary",t,1,occluded=occ)
        np.testing.assert_allclose(flow[...,0],-.125*3.5/2)
        assert not valid[3,3] and not valid[:,0].any()
        bundle.add(s,"stationary",t,1,flow,valid,occ)
    bundle.save(tmp_path/"cond_stationary.npz")
    (tmp_path/"scene.json").write_text(json.dumps(s))
    (tmp_path/"complete.json").write_text("{}")
    (tmp_path/"stationary").mkdir()
    for i in range(4):
        Image.new("RGB",(7,7)).save(tmp_path/"stationary"/f"{i:04d}.png")
    exact=load_field(tmp_path,"stationary",1,1)
    assert not exact["approximate"]
    np.testing.assert_array_equal(exact["valid"],valid)
    assert np.all(exact["instance"]==255)
    approximate=load_field(tmp_path,"stationary",0,2)
    assert approximate["approximate"]
    np.testing.assert_allclose(approximate["flow"][...,0],-.25*3.5/2)

def test_atomic_failure(tmp_path):
    path=tmp_path/"cond.npz"
    path.write_bytes(b"prior")
    with pytest.raises(RuntimeError):
        with atomic(path) as f:
            f.write(b"partial")
            raise RuntimeError()
    assert path.read_bytes()==b"prior" and list(tmp_path.iterdir())==[path]
    with atomic(path) as f:
        f.write(b"complete")
    assert path.read_bytes()==b"complete"

def test_phase_a_parent():
    if not os.environ.get("PHASE_A_PARENT"):
        pytest.skip("Set PHASE_A_PARENT to the archived benchmark directory")
    root=Path(os.environ["PHASE_A_PARENT"])
    s=json.loads((root/"scene.json").read_text())
    maximum=0.
    for c in s["conditions"]:
        for path in (root/c).glob("*_reference.npz"):
            t=int(path.name[:4])
            with np.load(path) as a:
                z,ids=a["depth"],a["instance"]
                for k in s["flow_steps"]:
                    if t+k>=s["frames"]:continue
                    f,v=derive_flow(z,ids,s,c,t,k,occluded=a[f"occluded_k{k}"])
                    np.testing.assert_array_equal(v,a[f"valid_k{k}"])
                    err=np.linalg.norm(f[v]-a[f"flow_k{k}"][v],axis=-1)
                    assert np.percentile(err,99.9)<=1e-4
                    maximum=max(maximum,float(err.max()))
    print("Phase A maximum endpoint error (px)",maximum)
    assert maximum<=1e-3

def test_pooled_error_quantile():
    from compact import ParentErrors
    rng=np.random.default_rng(17)
    scene=dict(frames=16,reference_size=32,conditions=["stationary","translating"],flow_steps=[1,3,9])
    collector=ParentErrors(scene)
    samples=[rng.normal(size=700) for _ in range(30)]
    samples[-1]*=100
    for values in samples:
        collector.add(values)
    assert collector.summary()["p999_px"]==pytest.approx(np.percentile(np.concatenate(samples),99.9))
