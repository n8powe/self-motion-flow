"""Blender integration tests. Set BLENDER to the executable if outside PATH."""
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "generator"))
from worlds import project


@pytest.fixture(scope="module")
def renders(tmp_path_factory):
    if os.environ.get("REGISTRATION_FIXTURE"):
        return Path(os.environ["REGISTRATION_FIXTURE"])
    root = tmp_path_factory.mktemp("render")
    subprocess.run([os.environ.get("BLENDER", "blender"), "-b", "--factory-startup",
                    "--python-exit-code", "1", "-P", str(Path(__file__).with_name(
                        "render_registration_fixture.py")), "--", str(root)], check=True)
    return root


def image(path):
    data = cv2.imread(str(path))
    assert data is not None
    return data.astype(np.float32) / 255


@pytest.mark.parametrize("label,size", [("legacy", 128), ("attached", 128), ("native", 256)])
def test_plane(renders, label, size):
    folder = renders / label
    scene = json.loads((folder / "scene.json").read_text())
    with np.load(folder / "absent/0000_reference.npz") as ref:
        depth = ref["depth"]
        assert depth.shape == (size, size)
        np.testing.assert_allclose(depth, 4, atol=2e-6)
        y, x = np.indices(depth.shape)
        f = size / 2
        c = (size - 1) / 2
        xyz = np.stack([(x-c)*depth/f, -(y-c)*depth/f, 4-depth], -1)
        uv = np.stack([x, y], -1)
        np.testing.assert_allclose(project(scene, xyz, 0, size)[0], uv, atol=1e-6)
        np.testing.assert_allclose(ref["flow"][..., 0], -0.005 * f / 4, atol=2e-5)
        np.testing.assert_allclose(ref["flow"][..., 1], 0, atol=2e-5)


def test_registration(renders):
    for label in ["legacy", "attached", "native"]:
        folder = renders / label
        conds = ["moving"] if label == "legacy" else ["moving", "rotating"]
        base = image(folder / "static/0000.png")
        for condition in conds:
            d = folder / condition
            np.testing.assert_array_equal(image(d / "0000.png"), base)
            with np.load(d / "0000_reference.npz") as ref:
                flow = ref["flow"]
                mask = cv2.erode(ref["occupancy"].astype("uint8"), np.ones((5,5), "uint8")).astype(bool) & ref["valid"]
                assert mask.any()
                h, w = mask.shape
                im0, im1 = [cv2.resize(image(d / f"{t:04d}.png"), (w,h), interpolation=cv2.INTER_AREA) for t in [0,1]]
                y,x = np.indices(mask.shape, dtype=np.float32)
                warped = cv2.remap(im1, x+flow[...,0], y+flow[...,1], cv2.INTER_LINEAR)
                geom = np.abs(warped-im0)[mask].mean()
                zero = np.abs(im1-im0)[mask].mean()
                print(label, condition, "target pixels", mask.sum(), "RGB MAE geometric/zero", geom, zero)
                if label != "legacy":
                    assert geom < 0.65 * zero
                if condition == "rotating":
                    # Independent analytic world-Z rotation; camera looks straight down.
                    depth = ref["depth"].astype(float)
                    f = w/2
                    c = (w-1)/2
                    X,Y = (x-c)*depth/f, -(y-c)*depth/f
                    theta = np.deg2rad(4)
                    u = f*(np.cos(theta)*X-np.sin(theta)*Y-0.005)/depth+c
                    v = -f*(np.sin(theta)*X+np.cos(theta)*Y)/depth+c
                    expected = np.stack([u-x,v-y], -1)
                    np.testing.assert_allclose(flow[mask], expected[mask], atol=1e-5)


def test_stationary_texture_spectrum(renders):
    # Radial power histogram of identical floor geometry across frames.
    bands = np.linspace(0, np.sqrt(0.5)+1e-8, 9)
    fy, fx = np.meshgrid(np.fft.fftfreq(256), np.fft.fftfreq(256), indexing="ij")
    window = np.outer(np.hanning(256), np.hanning(256))
    for label in ["legacy", "attached"]:
        hist = []
        for frame in range(3):
            grey = image(renders / label / "absent" / f"{frame:04d}.png").mean(-1)
            power = abs(np.fft.fft2((grey-grey.mean())*window))**2
            mass = np.histogram(np.hypot(fx,fy), bins=bands, weights=power)[0]
            hist.append(mass/mass.sum())
        print(label, "floor radial power fractions", np.mean(hist, axis=0))
        if label == "legacy":
            before = np.mean(hist, axis=0)
        else:
            assert abs(before-np.mean(hist, axis=0)).sum()/2 < 0.1

def test_direct_multistep_and_instances(renders):
    folder = renders / "native"
    with np.load(folder / "absent/0000_reference.npz") as ref:
        z = ref["depth"]
        expected = -3*.005 * (z.shape[0]/2)/z
        np.testing.assert_allclose(ref["flow_k3"][...,0], expected,atol=1e-5)
        np.testing.assert_allclose(ref["flow_k3"][...,1],0,atol=1e-5)
    for f in folder.glob("*/*_reference.npz"):
        with np.load(f) as ref:
            assert ref["instance"].dtype==np.int16
            np.testing.assert_array_equal(ref["instance"]==0,ref["occupancy"])
            assert ("flow_k3" in ref)==f.name.startswith("0000")
