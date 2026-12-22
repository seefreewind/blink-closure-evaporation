"""Check the secant across a change of curvature and weak interval forcing."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from thinfilm_ale.blink1d import Blink, cycle
from thinfilm_ale.diagnostics import measures
from thinfilm_ale.mesh2d import Grid
from thinfilm_ale.mobility import mobility
from thinfilm_ale.params import Params
from thinfilm_ale.solver1d import evolve as advance1
from thinfilm_ale.solver2d import evolve as advance2


def curvature():
    c = Params(A=8.0, precursor=0.05, closed=True, tolerance=1e-13)
    s = np.linspace(0, 1, 65)
    old = 0.09 + 0.035 * np.cos(2 * np.pi * s)
    one = []
    for t, h, p, g, _it, retry in advance1(old, lambda t: 1.0, 0.02, 0.001, c):
        de = measures(h, 1.0, c)["energy"] - measures(old, 1.0, c)["energy"]
        m = mobility(h[:-1], h[1:])[0]
        defect = (
            de
            + (0.5 * np.sum(np.diff(h - old) ** 2) + g.dt * (m @ np.diff(p) ** 2))
            / g.dx
        )
        one.append(
            dict(
                t=t,
                minimum=h.min(),
                maximum=h.max(),
                dE=de,
                defect=defect,
                retries=retry,
            )
        )
        old = h
    grid = Grid(16)
    start = 0.09 + 0.035 * np.cos(2 * np.pi * grid.X).prod(axis=1)
    two = []
    for row, u, _ in advance2(
        grid, lambda x, t: x, start, 0.001, 0.02, c=replace(c, tolerance=1e-14)
    ):
        two.append(
            {k: row[k] for k in one[0] if k != "maximum"} | dict(maximum=u.max())
        )
    for run in [one, two]:
        assert all(
            v["minimum"] > 0 and v["dE"] <= 0 and abs(v["defect"]) < 1e-10 for v in run
        )
        assert any(v["minimum"] < 4 * c.precursor / 3 < v["maximum"] for v in run)
        print(
            len(run),
            min(v["minimum"] for v in run),
            max(v["dE"] for v in run),
            max(abs(v["defect"]) for v in run),
            sum(v["minimum"] < 4 * c.precursor / 3 < v["maximum"] for v in run),
            flush=True,
        )
    return dict(interval=one, square=two)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/phase6"))
    out = p.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    result = curvature()
    (out / "curvature.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    rows = []
    for e in [0.0, 0.02, 0.04]:
        r, z = cycle(Blink(Ma=0.005, E=e))
        line = min(x["line"] for x in r if x["line"] is not None)
        rows.append(
            dict(
                E=e,
                Ma=0.005,
                minimum=line,
                min_sigma=1 - 0.005 * z[:, 2, :].max(),
                steps=len(r) - 1,
                retries=sum(x["retries"] for x in r),
            )
        )
        print(rows[-1], flush=True)
    (out / "weak_interval.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
