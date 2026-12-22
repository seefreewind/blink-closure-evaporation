import numpy as np
import pytest

from thinfilm_ale.gate3a import free_stream
from thinfilm_ale.mesh2d import Geometry, Grid


def test_stream():
    r = free_stream()
    assert r[-1]["t"] == 1.0
    assert max(x["error"] for x in r) < 1e-13
    assert max(x["gcl"] for x in r) < 1e-13


def test_swept():
    grid = Grid(8)
    old = grid.X
    new = old * [0.65, 0.5] + [0.14, -0.32]
    g = Geometry(grid, old, new, 0.08)
    assert g.gcl < 1e-13
    assert g.k.min() >= 0
    assert max(abs(g.K @ np.ones(len(old)))) < 1e-13
    with pytest.raises(ValueError):
        Geometry(grid, old, old @ np.array([[1.0, 0.0], [0.2, 1.0]]), 0.08)
