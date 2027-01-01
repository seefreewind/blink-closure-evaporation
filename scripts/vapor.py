"""Partitioned quasi-static vapor diffusion and postblink liquid transport."""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import diags, kron
from scipy.sparse.linalg import cg

from thinfilm_ale.blink2d import cycle
from thinfilm_ale.mesh2d import Geometry
from thinfilm_ale.mobility import mobility
from thinfilm_ale.palpebral2d import Eye
from thinfilm_ale.solver2d import Params, step

root = Path(__file__).resolve().parents[1]


class Gas:
    def __init__(self, g, L, nz):
        self.w = g.M.diagonal()
        self.d = L / nz
        a = np.ones(nz)
        a[0] = 0.5
        T = diags([-np.ones(nz - 1), 2 * a, -np.ones(nz - 1)], [-1, 0, 1])
        self.B = (kron(T, g.M) / self.d + self.d * kron(diags(a), g.K)).tocsr()
        self.u = None

    def solve(self, h, k, rh, chi):
        w = self.w
        v = w / (1 / k + chi * h)
        a = self.B + diags(np.pad(v, (0, self.B.shape[0] - len(w))))
        rhs = np.zeros(a.shape[0])
        rhs[: len(w)] = v * (1 - rh)
        self.u, info = cg(
            a, rhs, x0=self.u, M=diags(1 / a.diagonal()), rtol=2e-11, atol=0
        )
        assert info == 0
        j = v * (1 - rh - self.u[: len(w)]) / w
        err = w @ (j - self.u[-len(w) :] / self.d)
        assert min(j) > 0 and abs(err) < 1e-7
        return 0.6 * j, err


def run(n, nz, level, pct):
    eye = Eye(
        nx=n,
        ny=n * 2 // 3,
        gap=1 - pct / 100,
        down=0.10 / 30.5,
        pause=0.03 / 30.5,
        up=0.21 / 30.5,
        dt=0.0025 / 30.5,
        hold=0,
    )
    _, snap = cycle(eye, False, False, exchange=1.0)
    x, h0, _, _ = snap["opening"]
    grid = eye.grid()
    dt = 0.005 / level
    g = Geometry(grid, x, x, dt)
    g.lids = (grid.X[:, 1] == 0) | (grid.X[:, 1] == 1)
    w = g.M.diagonal()
    j = len(w) // 2
    c = Params(A=1, precursor=0.05, pin=2.0, closed=True, tolerance=2e-9)

    def spot(s):
        return np.exp(-np.sum(x * x, axis=1) / (2 * s * s))

    conditions = [(1, 0.4, 0.1, 1.2)]
    if (n, nz, level, pct) == (48, 6, 1, 90):
        conditions += (
            [(L, 0.4, 0.1, 1.2) for L in [0.5, 2]]
            + [(1, r, 0.1, 1.2) for r in [0.3, 0.6]]
            + [(1, 0.4, ch, 1.2) for ch in [0, 0.3]]
            + [(1, 0.4, 0.1, a) for a in [0.6, 2.4]]
        )
    file = root / "results/vapor" / f"gas_{n}_{nz}_{level}_{pct}.csv"
    with file.open("w") as f:
        wr = csv.writer(f)
        wr.writerow(
            "L rh chi ref case amp t center minimum flux total outlet_error mass_error cumulative supply volume".split()
        )
        for L, rh, chi, ref in conditions:
            gas = Gas(g, L, nz)

            def initial(s, a, gas=gas, rh=rh, chi=chi):
                return gas.solve(h0, 1 / 3 + a * spot(s), rh, chi)[0]

            target = initial(0.8, ref)
            if (n, nz, level, pct) == (48, 6, 1, 90):
                amps = (
                    np.r_[0, np.geomspace(0.01, 1e4, 73)]
                    if chi
                    else np.r_[0, np.geomspace(0.01, 100, 49)]
                )
                rates = np.array([initial(2, a)[j] for a in amps])
                np.savetxt(
                    file.parent / f"scan_{L}_{rh}_{chi}_{ref}.csv",
                    np.c_[amps, rates, np.full_like(amps, target[j])],
                    delimiter=",",
                    header="amplitude,center,target",
                    comments="",
                )
                hits = np.flatnonzero(rates >= target[j])
                peak = (
                    brentq(
                        lambda a, target=target: initial(2, a)[j] - target[j],
                        0,
                        amps[hits[0]],
                    )
                    if len(hits)
                    else None
                )
            else:
                peak = brentq(
                    lambda a, target=target: initial(2, a)[j] - target[j], 0, 100
                )
            total = brentq(
                lambda a, target=target: w @ (initial(2, a) - target), 0, ref
            )
            for label, s, amp in [
                ("U", 2, 0),
                ("N", 0.8, ref),
                ("P", 2, peak),
                ("Q", 2, total),
            ]:
                if amp is None:
                    continue
                h, p = h0.copy(), np.zeros_like(h0)
                vol = loss = net = 0.0
                for i in range(1, 30 * level + 1):
                    J, err = gas.solve(h, 1 / 3 + amp * spot(s), rh, chi)
                    h, p, _ = step(h, p, g, c, -J, [], False)
                    m = mobility(h[grid.i], h[grid.j])[0]
                    net -= dt * (grid.B @ (m * g.k * (grid.B.T @ p)))[j] / w[j]
                    vol += dt * (w @ J)
                    loss += dt * J[j]
                    mass = w @ (h - h0) + vol
                    assert (
                        abs(mass) < 1e-8
                        and h.min() > 0
                        and abs(h[j] - h0[j] + loss - net) < 1e-6
                    )
                    wr.writerow(
                        [
                            L,
                            rh,
                            chi,
                            ref,
                            label,
                            amp,
                            i * dt,
                            h[j],
                            h.min(),
                            J[j],
                            w @ J,
                            err,
                            mass,
                            loss,
                            net,
                            vol,
                        ]
                    )
                print(
                    file.name, L, rh, chi, ref, label, h[j], amp, loss, vol, flush=True
                )
                f.flush()


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
