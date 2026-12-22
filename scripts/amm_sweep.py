"""Paired hold experiments. Use the public version 1.0.0 equations unchanged."""

import csv
from pathlib import Path

import numpy as np

from thinfilm_ale.blink2d import cycle, troughs
from thinfilm_ale.mesh2d import Geometry
from thinfilm_ale.mobility import mobility
from thinfilm_ale.palpebral2d import Eye
from thinfilm_ale.solver1d import NewtonFailure
from thinfilm_ale.solver2d import Params, step

out = Path(__file__).resolve().parents[1] / "results/amm"


def run(n, closure, paired=False):
    b = Eye(
        nx=n,
        ny=n * 2 // 3,
        gap=1 - closure / 100,
        dt=0.005 if paired and n == 48 else 0.01,
        hold=0.0,
    )
    rows, snaps = cycle(b, False, False)
    x, h0, _, _ = snaps["opening"]
    grid = b.grid()
    g = Geometry(grid, x, x, b.dt)
    g.lids = (grid.X[:, 1] == 0) | (grid.X[:, 1] == 1)
    w = g.M.diagonal()
    j = len(w) // 2
    assert np.linalg.norm(x[j]) < 1e-12
    c = Params(A=b.A, precursor=0.05, pin=2.0, closed=True, tolerance=2e-9)
    assert all(r["minimum"] > 0 and r["kmin_all"] >= -1e-12 for r in rows)
    cases = [(0, 1.4)] + [
        (e, s) for e in ([2, 4, 6] if n == 48 else [4, 6]) for s in [0.8, 1.4, 2.0]
    ]
    if paired:

        def extent(s):
            return w @ np.exp(-np.sum(x * x, axis=1) / (2 * s * s))

        cases = (
            [(0, 1.4)]
            + [(6.0, s) for s in [0.8, 1.4, 2.0]]
            + [(6.0 * extent(0.8) / extent(s), s) for s in [1.4, 2.0]]
        )
    results = []
    for e, s in cases:
        h = h0.copy()
        p = np.zeros_like(h)
        J = b.E + e * np.exp(-np.sum(x * x, axis=1) / (2 * s * s))
        net = 0.0
        for k in range(round((0.15 if paired else 0.2) / b.dt) + 1):
            if k:
                try:
                    h, p, it = step(h, p, g, c, -J, [], False)
                except NewtonFailure:
                    print("failure", n, closure, e, s, k, flush=True)
                    break
                m = mobility(h[grid.i], h[grid.j])[0]
                net -= g.dt * (grid.B @ (m * g.k * (grid.B.T @ p)))[j] / w[j]
            t = k * g.dt
            defect = h[j] - h0[j] + J[j] * t - net
            mass = w @ (h - h0 + J * t)
            assert min(h) > 0 and abs(mass) < 1e-8 and abs(defect) < 1e-6
            results.append(
                dict(
                    nx=n,
                    closure=closure,
                    peak=e,
                    width=s,
                    k=k,
                    time=t,
                    hmin=h.min(),
                    supply=net,
                    removed=J[j] * t,
                    total_removed=(w @ J) * t,
                    defect=defect,
                    mass=mass,
                    **troughs(h, b),
                )
            )
    folder = out / "matched" if paired else out
    folder.mkdir(exist_ok=True)
    for name, data in [("blink", rows), ("hold", results)]:
        with (folder / f"{name}_{n}_{closure}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data[0])
            writer.writeheader()
            writer.writerows(data)
    print(n, closure, len(results), flush=True)


if __name__ == "__main__":
    out.mkdir(exist_ok=True)
    for nx in [48, 96]:
        for pct in [30, 50, 70, 90, 95] if nx == 48 else [30, 90, 95]:
            run(nx, pct)

    for pct in [30, 90]:
        run(48, pct, True)
    for pct in [30, 90]:
        run(96, pct, True)
