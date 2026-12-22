"""Fast blink sensitivity with independent wetting and time-step controls."""

import csv
import sys
from pathlib import Path

import numpy as np
from amm_refine import Eye, Geometry, NewtonFailure, Params, cycle, step

out = Path(__file__).resolve().parents[1] / "results/fast"


def run(n, pct, A, level, arithmetic=0, exchange=0):
    out.mkdir(parents=True, exist_ok=True)
    base = out / f"fast_{n}_{pct}_{A}_{level}"
    if arithmetic:
        base = base.with_name(base.name + "_arith")
    if exchange:
        base = base.with_name(base.name + f"_exchange{exchange}")
    clock = 30.5
    b = Eye(
        nx=n,
        ny=n * 2 // 3,
        gap=1 - pct / 100,
        down=0.1 / clock,
        pause=0.03 / clock,
        up=0.21 / clock,
        dt=0.0025 / clock / level,
        hold=0,
        A=A,
    )
    try:
        rows, snap = cycle(
            b, False, False, arithmetic=bool(arithmetic), exchange=exchange / 100
        )
    except NewtonFailure as e:
        print(base.name, e, flush=True)
        base.with_suffix(".txt").write_text(str(e))
        return
    with open(str(base) + "_motion.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    x, h0, _, _ = snap["opening"]
    grid = b.grid()
    gs = {}

    def geo(dt):
        if dt not in gs:
            g = Geometry(grid, x, x, dt)
            g.lids = (grid.X[:, 1] == 0) | (grid.X[:, 1] == 1)
            gs[dt] = g
        return gs[dt]

    cap = 0.005 / level
    w = geo(cap).M.diagonal()
    j = len(w) // 2
    c = Params(
        arithmetic=bool(arithmetic),
        A=A,
        precursor=0.05,
        pin=2.0,
        closed=True,
        tolerance=2e-9,
    )

    def shape(s):
        return np.exp(-np.sum(x * x, axis=1) / (2 * s * s))

    cases = (
        [(0.02, 0, 1.4), (11.3 * clock / 3282, 0, 1.4)]
        + [(0.02, 6, s) for s in [0.8, 1.4, 2]]
        + [(0.02, 6 * (w @ shape(0.8)) / (w @ shape(s)), s) for s in [1.4, 2]]
    )
    # Fine sealed adaptive diagnostic was stopped after both controls failed.
    if (n, pct, A, level, arithmetic, exchange) == (96, 30, 1, 1, 0, 0):
        cases = cases[:2]
    print(base.name, "opening", h0.min(), h0[j], flush=True)
    with base.with_suffix(".csv").open("w") as f:
        wr = csv.writer(f)
        wr.writerow(
            "bg peak width time dt center minimum mass_error iterations status".split()
        )
        for bg, peak, s in cases:
            h, p = h0.copy(), np.zeros_like(h0)
            J = bg + peak * shape(s)
            t = 0.0
            dt = cap
            wr.writerow([bg, peak, s, t, 0, h[j], min(h), 0, 0, "start"])
            while t < 0.15 - 1e-13:
                dt = min(dt, 0.15 - t)
                try:
                    u, v, it = step(h, p, geo(dt), c, -J, [], False)
                except NewtonFailure as err:
                    wr.writerow(
                        [
                            bg,
                            peak,
                            s,
                            t,
                            dt,
                            h[j],
                            min(h),
                            w @ (h - h0 + t * J),
                            "",
                            str(err),
                        ]
                    )
                    dt /= 2
                    if dt < 1e-9:
                        break
                    continue
                t += dt
                h, p = u, v
                err = w @ (h - h0 + t * J)
                assert abs(err) < 1e-8 and min(h) > 0
                wr.writerow([bg, peak, s, t, dt, h[j], min(h), err, it, "ok"])
                dt = min(cap, 2 * dt)
            print(base.name, peak, s, t, h[j], min(h), flush=True)
            f.flush()


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
