import numpy as np

from thinfilm_ale.gate3a import energy_case, focal
from thinfilm_ale.mesh2d import Geometry, Grid
from thinfilm_ale.params import Params
from thinfilm_ale.solver2d import system


def test_energy():
    r = energy_case()
    assert max(x["dE"] for x in r) <= 1e-12
    assert max(abs(x["defect"]) for x in r) < 1e-12


def test_focal():
    r, _, _ = focal()
    assert r[-1]["t"] == 1.6e-6 and min(x["minimum"] for x in r) > 0
    assert focal(True)[0][-1]["minimum"] < 0


def test_derivative():
    grid = Grid(5)
    rng = np.random.default_rng(67)
    h, p, u, v = rng.random((4, len(grid.X)))
    h += 0.12
    for base in (False, True):
        g = Geometry(grid, grid.X, grid.X * [1, 0.9], 0.01, base)
        args = h * 0.95, g, Params(A=3, baseline=base), lambda x: (-x * x, -2 * x)
        _, J = system(h, p, *args)
        eps = 1e-6
        fd = (
            system(h + eps * u, p + eps * v, *args, jac=False)
            - system(h - eps * u, p - eps * v, *args, jac=False)
        ) / (2 * eps)
        np.testing.assert_allclose(fd, J @ np.r_[u, v], atol=1e-8, rtol=1e-7)
