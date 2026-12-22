from dataclasses import replace

import numpy as np
import pytest

from thinfilm_ale import solver1d, solver2d
from thinfilm_ale.comparison import run, variants
from thinfilm_ale.mesh1d import Mesh
from thinfilm_ale.mesh2d import Geometry, Grid
from thinfilm_ale.palpebral2d import Eye
from thinfilm_ale.params import Params
from thinfilm_ale.surface2d import advance, budget, coupled, sealed


@pytest.mark.parametrize("baseline", [False, True])
def test_original_settings_preserved(baseline):
    c = Params(baseline=baseline)
    assert (c.consistent, c.use_arithmetic, c.protected) == (
        baseline,
        baseline,
        not baseline,
    )
    assert replace(c, clip=baseline).protected == baseline


@pytest.mark.parametrize("mode,c", list(variants()))
def test_independent_switches_and_derivatives(mode, c):
    assert tuple(map(int, mode)) == (
        not c.consistent,
        not c.use_arithmetic,
        c.protected,
    )
    rng = np.random.default_rng(201)
    for dim in [1, 2]:
        if dim == 1:
            g = Mesh(7, 1, 0.97, 0.001)
            f = solver1d.system
            n = 8
        else:
            grid = Grid(4)
            g = Geometry(grid, grid.X, grid.X * [1, 0.97], 0.001, c.consistent)
            f = solver2d.system
            n = len(grid.X)
        h, p, dh, dp = rng.random((4, n))
        h += 0.8
        args = h * 0.99, g, c
        r, J = f(h, p, *args)
        eps = 1e-6
        fd = (
            f(h + eps * dh, p + eps * dp, *args, jac=False)
            - f(h - eps * dh, p - eps * dp, *args, jac=False)
        ) / (2 * eps)
        np.testing.assert_allclose(fd, J @ np.r_[dh, dp], atol=2e-8, rtol=1e-7)
        np.testing.assert_array_equal(r, f(h, p, *args, jac=False))


def test_surface_derivative_normal_flux_and_identity():
    b = Eye(nx=12, ny=8)
    grid = b.grid()
    x = b.nodes(grid.X, 0.028)
    y = b.nodes(grid.X, 0.032)
    g = sealed(grid, x, y, 0.004)
    prev = sealed(grid, x, x, 0.004)
    rng = np.random.default_rng(431)
    h, p, u, h0, u0 = rng.uniform(0.7, 1.2, (5, len(x)))
    h[g.lids] = h0[g.lids] = 2
    old = h0, p, u0
    c = Params(A=1.0, precursor=0.05, closed=True, pin=2.0, tolerance=2e-9)
    sink = rng.random(len(h))
    z = np.r_[h, p, u]
    args = old, g, c, sink, 0.05
    r, J = coupled(z, *args)
    v = rng.normal(size=len(z))
    # Newton variations at a state satisfying the pins have dh=0 there.
    # Otherwise a central difference crosses the |hi-hj| < 1e-12
    # branch on every lid edge (a^3 instead of the exact quotient).
    v[: len(h)][g.lids] = 0
    eps = 1e-7
    fd = (
        coupled(z + eps * v, *args, jac=False) - coupled(z - eps * v, *args, jac=False)
    ) / (2 * eps)
    np.testing.assert_allclose(fd, J @ v, rtol=3e-6, atol=3e-8)
    # Also test unrestricted columns away from all near-diagonal switches.
    off = z.copy()
    off[: len(h)][g.lids] += rng.uniform(-0.02, 0.02, g.lids.sum())
    direction = rng.normal(size=len(z))
    _, Joff = coupled(off, *args)
    fd = (
        coupled(off + eps * direction, *args, jac=False)
        - coupled(off - eps * direction, *args, jac=False)
    ) / (2 * eps)
    np.testing.assert_allclose(fd, Joff @ direction, rtol=3e-6, atol=3e-8)
    rh, _, ru = np.split(r, 3)
    assert abs(sum(rh) - sum(g.M @ (h + g.dt * sink) - g.oldM @ h0)) < 1e-12
    assert abs(sum(ru) - sum(g.M @ u - g.oldM @ u0)) < 1e-12
    assert abs(budget((h, p, u), old, g, prev, c, sink, 0.05, r)["defect"]) < 1e-11
    state, _, r = advance(*args)
    assert min(state[0]) > 0 and min(state[2]) > 0
    assert abs(budget(state, old, g, prev, c, sink, 0.05, r)["defect"]) < 1e-10
    control = advance(old, g, c, sink, 0.0)[0]
    reference = solver2d.step(h0, p, g, c, -sink, [], False)[0]
    np.testing.assert_allclose(control[0], reference, rtol=1e-8, atol=1e-9)


def test_fixed_grid_rejection_is_not_completion():
    rows, info = run(1, "stress", dict(variants())["001"])
    assert info["status"] == "stalled" and len(rows) == 15
    assert min(r["minimum"] for r in rows) > 0
    assert info["attempt"] == 16


def test_all_matched_outcomes_and_archived_limits():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "results"
    records = json.loads((root / "phase6/comparisons.json").read_text())
    assert len(records) == 48
    for r in records:
        if r["case"] == "stress":
            target = (
                "positive"
                if r["mode"][0] == "1"
                else "stalled"
                if r["mode"][-1] == "1"
                else "nonpositive"
            )
            assert r["status"] == target
            if r["mode"] in ("000", "111"):
                gate, key = (
                    ("gate1", "Gate1C")
                    if r["dimension"] == 1
                    else ("gate3a", "Gate3A_3")
                )
                ref = json.loads((root / gate / f"{gate}_summary.json").read_text())
                kind = "baseline" if r["mode"] == "000" else "protected"
                assert r["minimum"] == pytest.approx(ref[key][kind]["min_h"], abs=1e-12)
        elif r["case"] == "decay":
            assert r["max_dE"] < 0 and r["max_defect"] < 2e-11
        else:
            assert r["L2"] > 0 and r["status"] == "positive"
