"""Backward Euler P1-P1 on moving triangles, physical no-flux and natural slope."""

from time import perf_counter

import numpy as np
from scipy.sparse import bmat, diags

from .disjoining import potential, secant
from .linalg import linear_step
from .mesh2d import Geometry
from .mobility import mobility
from .params import Params
from .solver1d import NewtonFailure


def system(h, p, old, g, c, load=0.0, jac=True):
    grid = g.grid
    B = grid.B
    m, a, b = mobility(h[grid.i], h[grid.j], c.use_arithmetic)
    f = g.dt * g.k * (B.T @ p)
    pi, dpi = secant(h, old, c) if c.A else (0.0, np.zeros_like(h))
    # Use identical lumped nodal loads in both schemes. A nonlinear source
    # callback returns the signed input and its nodal derivative.
    value, derivative = load(h) if callable(load) else (load, 0.0)
    volume = g.M @ np.ones_like(h)
    rh = g.M @ h - g.dt * volume * value - g.oldM @ old + g.adv @ h + B @ (m * f)
    rp = g.M @ (p + pi) - g.K @ h
    # Pinned boundary values replace the boundary pressure relations only.
    if c.pin is not None:
        rp[g.lids] = h[g.lids] - c.pin
    r = np.r_[rh, rp]
    if not jac:
        return r
    dh = g.M - g.dt * diags(volume * derivative) + g.adv + B @ g.edge(a * f, b * f)
    dp = B @ diags(g.dt * g.k * m) @ B.T
    ph, pp = g.M @ diags(dpi) - g.K, g.M
    if c.pin is not None:
        free = diags((~g.lids).astype(float))
        ph = free @ ph + diags(g.lids.astype(float))
        pp = free @ pp
    return r, bmat([[dh, dp], [ph, pp]], format="csc")


def energy(h, g, c):
    return 0.5 * (g.k @ (g.grid.B.T @ h) ** 2) + np.sum(g.M @ potential(h, c))


def step(old, p, g, c, load, stats, compute_cond=True):
    h = old.copy()
    args = old, g, c, load
    for i in range(c.iterations + 1):
        r, J = system(h, p, *args)
        norm = np.linalg.norm(r)
        if norm < c.tolerance and (not c.closed or abs(r[: len(h)].sum()) < 1e-12):
            return h, p, i
        if i == c.iterations:
            break
        delta, raw, scaled = linear_step(J, r, compute_cond=compute_cond)
        stats.append((raw, scaled))
        dh, dp = np.split(delta, 2)
        alpha = 1.0
        if c.protected and np.any(dh < 0):
            mask = dh < 0
            alpha = min(alpha, 0.99 * min(-h[mask] / dh[mask]))
        while alpha > 1e-11:
            u, v = h + alpha * dh, p + alpha * dp
            if (not c.protected or min(u) > 0) and np.linalg.norm(
                system(u, v, *args, jac=False)
            ) <= (1 - c.armijo * alpha) * norm:
                h, p = u, v
                break
            alpha *= 0.5
        else:
            break
    raise NewtonFailure(f"2D residual {norm:g} at iteration {i}")


DEFAULT = Params(tolerance=1e-13)


def evolve(grid, mapping, h, dt, end, source=lambda x, t: 0.0, c=DEFAULT):
    old = h
    p = np.zeros_like(h)
    size = dt
    t = 0.0
    x = mapping(grid.X, 0.0)
    while t < end:
        start = perf_counter()
        stats = []
        for retry in range(c.halvings + 1):
            target = min(t + size, end)
            if end - target < 1e-13 * end:
                target = end
            new = mapping(grid.X, target)
            g = Geometry(grid, x, new, target - t, c.consistent)
            try:
                h, p, it = step(old, p, g, c, source(new, target), stats)
                break
            except NewtonFailure:
                if retry == c.halvings:
                    raise
                size = g.dt / 2
        elapsed = perf_counter() - start
        B = g.grid.B
        m = mobility(h[grid.i], h[grid.j], c.use_arithmetic)[0]
        E = energy(h, g, c)
        row = dict(
            t=target,
            dt=g.dt,
            seconds=elapsed,
            iterations=it,
            retries=retry,
            raw=max((k[0] for k in stats), default=None),
            scaled=max((k[1] for k in stats), default=None),
            minimum=h.min(),
            mass=np.sum(g.M @ h),
            energy=E,
            gcl=g.gcl,
        )
        if c.A and np.array_equal(x, new):
            row["dE"] = E - energy(old, g, c)
            row["defect"] = (
                row["dE"]
                + 0.5 * (g.k @ (B.T @ (h - old)) ** 2)
                + g.dt * ((g.k * m) @ (B.T @ p) ** 2)
            )
        yield row, h, new
        if min(h) <= 0:
            return
        x, old, t = new, h, target
        size = min(dt, size * 1.25)
