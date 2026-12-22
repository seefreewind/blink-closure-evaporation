"""Matched benchmarks. An unsuccessful prescribed step ends that arm."""

from dataclasses import replace
from itertools import product

import numpy as np

from . import benchmarks as one
from . import gate3a as two
from . import solver1d, solver2d
from .mesh1d import Mesh
from .mesh2d import Geometry, Grid
from .mobility import mobility
from .params import Params


def variants():
    for lumped, entropy, clip in product([False, True], repeat=3):
        yield (
            "".join(str(int(x)) for x in (lumped, entropy, clip)),
            Params(
                consistent_mass=not lumped,
                arithmetic=not entropy,
                clip=clip,
                halvings=0,
            ),
        )


def run(dim, case, params):
    """Identical target times, geometry and loads within each comparison."""
    planar = dim == 2
    n = 24 if planar else 64
    c = replace(params, tolerance=1e-14 if planar else 2e-11)
    grid = Grid(n) if planar else None
    X = grid.X if planar else np.linspace(0, 1, n + 1)
    if case == "stress":
        steps, dt = 16, 1e-7

        def length(t):
            return 1 - 0.02 * np.sin(np.pi * t / 3.2e-6)

        r2 = np.sum((X - 0.5) ** 2, axis=1) if planar else (X - 0.5) ** 2
        h = 0.05 + 0.15 * (1 - np.exp(-r2 / 0.12**2))
    elif case == "smooth":
        steps, dt = (10 if planar else 100), 5e-5
        length = one.length
        h = (two if planar else one).exact(X, 0)
        c = replace(params, tolerance=1e-12)
    elif case == "decay":
        steps, dt = 10, 1e-4

        def length(t):
            return 1.0

        h = 0.14 + 0.04 * (
            np.cos(2 * np.pi * X).prod(axis=1) if planar else np.cos(2 * np.pi * X)
        )
    else:
        raise ValueError(case)
    p = np.zeros_like(h)
    log = []
    for i in range(1, steps + 1):
        t = i * dt
        if planar:
            x = two.vertical(X, length(t))
            g = Geometry(
                grid, two.vertical(X, length((i - 1) * dt)), x, dt, c.consistent
            )
            load = (
                -24000
                * np.exp(-np.sum((x - [0.5, 0.5 * length(t)]) ** 2, axis=1) / 0.025**2)
                if case == "stress"
                else two.forcing(x, t)
                if case == "smooth"
                else 0.0
            )
        else:
            g = Mesh(n, length((i - 1) * dt), length(t), dt)
            load = (
                -34500 * np.exp(-(((X - 0.5) / 0.008) ** 2))
                if case == "stress"
                else one.forcing(X, t)
                if case == "smooth"
                else 0.0
            )
        old = h
        try:
            if planar:
                h, p, it = solver2d.step(h, p, g, c, load, [], False)
            else:
                h, p, it = solver1d.step(h, p, g, c, load)
        except solver1d.NewtonFailure as exc:
            return log, dict(status="stalled", attempt=i, message=str(exc))
        if not np.all(np.isfinite(h)):
            raise ArithmeticError("nonfinite thickness")
        r = (solver2d if planar else solver1d).system(h, p, old, g, c, load, jac=False)
        row = dict(
            step=i,
            time=t,
            minimum=h.min(),
            iterations=it,
            balance=abs(sum(r[: len(h)])),
            norm=np.linalg.norm(r),
        )
        if case == "decay":
            left, j, k = (
                (grid.i, grid.j, g.k)
                if planar
                else (np.arange(n), np.arange(1, n + 1), np.full(n, 1 / g.dx))
            )
            m = mobility(h[left], h[j], c.use_arithmetic)[0]

            def grad(u, k=k, left=left, j=j):
                return k @ ((u[left] - u[j]) ** 2)

            de = (grad(h) - grad(old)) / 2
            row.update(
                dE=de,
                defect=de + grad(h - old) / 2 + dt * (k * m) @ (p[left] - p[j]) ** 2,
            )
        log.append(row)
        if h.min() <= 0:
            return log, dict(status="nonpositive", attempt=i)
    result = dict(status="positive", attempt=steps)
    if case == "smooth":
        if planar:
            error = two.error(grid, x, h, t)
        else:
            z, w = np.polynomial.legendre.leggauss(6)
            a = (1 + z) / 2
            diff = (
                h[:-1, None]
                + np.diff(h)[:, None] * a
                - one.exact(X[:-1, None] + a / n, t)
            )
            error = np.sqrt(g.dx / 2 * np.sum(w * diff**2))
        result.update(L2=error)
    return log, result
