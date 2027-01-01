"""Recheck the L=2 scan independently of the hold integration."""

import sys

import numpy as np
from vapor import Eye, Gas, Geometry, cycle, root


def run(n, nz):
    eye = Eye(
        nx=n,
        ny=n * 2 // 3,
        gap=1 - 90 / 100,
        down=0.1 / 30.5,
        pause=0.03 / 30.5,
        up=0.21 / 30.5,
        dt=0.0025 / 30.5,
        hold=0,
    )
    _, snap = cycle(eye, False, False, exchange=1.0)
    x, h, _, _ = snap["opening"]
    grid = eye.grid()
    gas = Gas(Geometry(grid, x, x, 0.005), 2, nz)

    def center(s, a):
        k = 1 / 3 + a * np.exp(-np.sum(x * x, axis=1) / (2 * s * s))
        return gas.solve(h, k, 0.4, 0.1)[0][len(h) // 2]

    target = center(0.8, 1.2)
    amps = np.r_[0, np.geomspace(0.01, 1e4, 73)]
    rates = np.array([center(2, a) for a in amps])
    np.savetxt(
        root / "results/vapor" / f"depth_{n}_{nz}.csv",
        np.c_[amps, rates, np.full_like(amps, target)],
        header="amplitude,center,target",
        comments="",
        delimiter=",",
    )
    print(n, nz, target, rates.max())


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
