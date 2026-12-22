"""Cross-study timing perturbation. No fitting to measured thinning."""

import csv

import numpy as np
from amm_refine import Eye, Geometry, NewtonFailure, Params, cycle, out, step


def experiment(n, pct):
    clock = 6.1 / 0.2
    eye = Eye(
        nx=n,
        ny=n * 2 // 3,
        gap=1 - pct / 100,
        down=0.10 / clock,
        pause=0.03 / clock,
        up=0.21 / clock,
        dt=0.0025 / clock,
        hold=0.0,
    )
    blink, snap = cycle(eye, False, False)
    x, h0, _, _ = snap["opening"]
    grid = eye.grid()
    g = Geometry(grid, x, x, 0.005)
    g.lids = (grid.X[:, 1] == 0) | (grid.X[:, 1] == 1)
    w = g.M.diagonal()
    j = len(w) // 2
    c = Params(A=1.0, precursor=0.05, pin=2.0, closed=True, tolerance=2e-9)

    def shape(s):
        return np.exp(-np.sum(x * x, axis=1) / (2 * s * s))

    cases = (
        [(0.02, 0.0, 1.4), (11.3 * clock / 3282, 0.0, 1.4)]
        + [(0.02, 6.0, s) for s in [0.8, 1.4, 2.0]]
        + [(0.02, 6.0 * (w @ shape(0.8)) / (w @ shape(s)), s) for s in [1.4, 2.0]]
    )
    with (out / f"clock_{n}_{pct}.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(
            "nx closure background peak width steps retries max_balance time center minimum hold_error nm_per_sec status".split()
        )
        for bg, peak, s in cases:
            J = bg + peak * shape(s)
            h, p = h0.copy(), np.zeros_like(h0)
            for k in range(31):
                row = [
                    n,
                    pct,
                    bg,
                    peak,
                    s,
                    len(blink),
                    sum(r["retries"] for r in blink),
                    max(r["residual"] for r in blink),
                    k * g.dt,
                ]
                if k:
                    try:
                        h, p, _ = step(h, p, g, c, -J, [], False)
                    except NewtonFailure as ex:
                        wr.writerow(row + ["", "", "", "", str(ex)])
                        break
                err = w @ (h - h0 + k * g.dt * J)
                assert abs(err) < 1e-8 and h.min() > 0
                wr.writerow(
                    row
                    + [
                        h[j],
                        min(h),
                        err,
                        (h0[j] - h[j]) * 3282 / (k * g.dt * clock) if k else "",
                        "ok",
                    ]
                )
            print(n, pct, bg, peak, s, h0[j], h[j], k, flush=True)


if __name__ == "__main__":
    out.mkdir(parents=True, exist_ok=True)
    for n in [48, 96]:
        for pct in [30, 90]:
            try:
                experiment(n, pct)
            except NewtonFailure as exc:
                with (out / f"clock_{n}_{pct}.csv").open("w", newline="") as f:
                    wr = csv.writer(f)
                    wr.writerow(["nx", "closure", "phase", "status"])
                    wr.writerow([n, pct, "moving", str(exc)])
                print(n, pct, str(exc), flush=True)
