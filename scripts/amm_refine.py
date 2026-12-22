"""Matched width and failure sensitivity. Keep each output independent of v1.1.0."""

import csv
from pathlib import Path

import numpy as np

from thinfilm_ale.blink2d import cycle
from thinfilm_ale.mesh2d import Geometry
from thinfilm_ale.mobility import mobility
from thinfilm_ale.palpebral2d import Eye
from thinfilm_ale.solver1d import NewtonFailure
from thinfilm_ale.solver2d import Params, step

out = Path(__file__).resolve().parents[1] / "results/refinement"


def block(n, pct, dt):
    eye = Eye(nx=n, ny=n * 2 // 3, gap=1 - pct / 100, dt=dt, hold=0.0)
    blink, snap = cycle(eye, False, False)
    x, h0, _, _ = snap["opening"]
    grid = eye.grid()
    g = Geometry(grid, x, x, dt)
    g.lids = (grid.X[:, 1] == 0) | (grid.X[:, 1] == 1)
    w = g.M.diagonal()
    j = len(w) // 2
    c = Params(A=1.0, precursor=0.05, pin=2.0, closed=True, tolerance=2e-9)

    def shape(s):
        return np.exp(-np.sum(x * x, axis=1) / (2 * s * s))

    cases = [(6.0, s) for s in [0.8, 1.4, 2.0]] + [
        (6.0 * (w @ shape(0.8)) / (w @ shape(s)), s) for s in [1.4, 2.0]
    ]
    if n == 96 and dt == 0.01:
        cases = cases[1:3]
    with (out / f"run_{n}_{pct}_{round(1 / dt)}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            "nx closure dt peak width reopening blink_steps blink_retries target status newton minimum center local_budget supply mass_error".split()
        )
        for peak, s in cases:
            J = eye.E + peak * shape(s)
            h, p = h0.copy(), np.zeros_like(h0)
            for k in range(
                1,
                round((0.20 if pct == 30 and peak == 6 and s > 0.8 else 0.15) / dt) + 1,
            ):
                budget = h[j] - dt * J[j]
                meta = [
                    n,
                    pct,
                    dt,
                    peak,
                    s,
                    h0[j],
                    len(blink),
                    sum(r["retries"] for r in blink),
                    k * dt,
                ]
                try:
                    u, v, it = step(h, p, g, c, -J, [], False)
                except NewtonFailure as err:
                    writer.writerow(meta + [str(err), "", "", "", budget, "", ""])
                    print(meta, err, budget, flush=True)
                    break
                h, p = u, v
                m = mobility(h[grid.i], h[grid.j])[0]
                supply = -dt * (grid.B @ (m * g.k * (grid.B.T @ p)))[j] / w[j]
                mass = w @ (h - h0 + k * dt * J)
                assert (
                    h.min() > 0
                    and abs(mass) < 1e-8
                    and abs(h[j] - budget - supply) < 1e-6
                )
                writer.writerow(meta + ["ok", it, h.min(), h[j], budget, supply, mass])
    print("done", n, pct, dt, flush=True)


if __name__ == "__main__":
    out.mkdir(exist_ok=True)
    for n, dts in [(48, [0.01, 0.005, 0.0025]), (96, [0.01, 0.005])]:
        for dt in dts:
            for pct in [30, 90]:
                if (n, dt, pct) != (96, 0.01, 90):
                    block(n, pct, dt)
