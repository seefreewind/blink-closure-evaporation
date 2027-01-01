"""Analytical vapor resistance and nonuniform conservation checks."""

import sys
from pathlib import Path

import numpy as np
import pytest

from thinfilm_ale.mesh2d import Geometry
from thinfilm_ale.palpebral2d import Eye

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from vapor import Gas


@pytest.mark.parametrize("depth,layers", [(0.5, 4), (1.0, 6), (2.0, 12)])
def test_uniform_resistance(depth, layers):
    eye = Eye(nx=12, ny=8)
    grid = eye.grid()
    x = eye.nodes(grid.X, 0)
    g = Geometry(grid, x, x, 0.01)
    gas = Gas(g, depth, layers)
    h = np.ones(len(x)) * 1.4
    J, err = gas.solve(h, 0.8, 0.4, 0.1)
    assert np.max(abs(J - 0.6 * 0.6 / (depth + 1 / 0.8 + 0.14))) < 1e-9
    assert abs(err) < 1e-8
    k = 1 + np.exp(-np.sum(x * x, axis=1))
    u, err = gas.solve(h, k, 0.4, 0.1)
    v, _ = gas.solve(h * 2, k, 0.4, 0.1)
    assert abs(err) < 1e-8 and gas.w @ u > gas.w @ v
