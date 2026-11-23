"""Analytic subpixel registration checks for the production preflight."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from photometric import SHIFTS,fit,interior


def test_offset_fit_recovers_physical_sign():
    target=np.array([.12,-.08])
    surface=[.01+np.sum((np.array(offset)-target)**2) for offset in SHIFTS]
    result=fit(surface)
    np.testing.assert_allclose([result["dx"],result["dy"]],target,atol=1e-12)
    assert result["positive_curvature"]


def test_depth_edge_excludes_both_sides_and_neighbours():
    z=np.ones((7,10))
    z[:,5:]=2
    keep=interior(z,.1)
    assert not np.any(keep[:,3:7])
    assert np.all(keep[:,:3]) and np.all(keep[:,7:])
