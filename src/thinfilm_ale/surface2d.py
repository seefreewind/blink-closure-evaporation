"""Exploratory three-field extension on sealed planar grids."""

from dataclasses import replace

import numpy as np
from scipy.sparse import bmat, diags

from .blink2d import troughs
from .disjoining import potential, secant
from .mesh2d import Geometry
from .mobility import mobility
from .palpebral2d import cases
from .params import Params
from .solver1d import NewtonFailure
from .solver2d import energy, linear_step, system


def sealed(grid, x, new, dt):
    g = Geometry(grid, x, new, dt)
    g.adv = g.adv - diags(g.boundary)
    g.lids = (grid.X[:, 1] == 0) | (grid.X[:, 1] == 1)
    return g


def coupled(y, old, g, c, sink, ma, pe=1.0, jac=True):
    h, p, u = np.split(y, 3)
    grid = g.grid
    i, j, B = grid.i, grid.j, grid.B
    film = system(h, p, old[0], g, c, -sink, jac)
    a = (h[i] + h[j]) / 2
    dp = B.T @ p
    dc = B.T @ u
    w = g.dt * g.k
    tang = w * ma * dc
    film_flux = 0.5 * a * a * tang
    velocity = g.flux + 0.5 * w * a * a * dp + a * tang
    donor = np.where(velocity >= 0, u[i], u[j])
    rs = g.M @ u - g.oldM @ old[2] + B @ (velocity * donor + w * dc / pe)
    f, F = film if jac else (film, None)
    res = np.r_[f, rs]
    res[: len(h)] += B @ film_flux
    if not jac:
        return res
    n = len(h)

    def average(v):
        return B @ g.edge(v / 2, v / 2)

    def jump(v):
        return B @ diags(v) @ B.T

    direct = B @ g.edge(np.maximum(velocity, 0), np.minimum(velocity, 0))
    J = bmat(
        [
            [F[:n, :n] + average(a * tang), F[:n, n:], jump(w * ma * a * a / 2)],
            [F[n:, :n], F[n:, n:], None],
            [
                average(donor * (w * a * dp + tang)),
                jump(donor * w * a * a / 2),
                g.M + direct + jump(w * (1 / pe + donor * a * ma)),
            ],
        ],
        format="csc",
    )
    return res, J


def advance(old, g, c, sink, ma):
    y = np.concatenate(old)
    args = old, g, c, sink, ma
    for it in range(c.iterations + 1):
        r, J = coupled(y, *args)
        norm = np.linalg.norm(r)
        if (
            norm < c.tolerance
            and max(abs(b.sum()) for b in np.split(r, 3)[::2]) < 1e-12
        ):
            return tuple(np.split(y, 3)), it, r
        if it == c.iterations:
            break
        step = linear_step(J, r, compute_cond=False)[0]
        alpha = 1.0
        for value, inc in zip(np.split(y, 3)[::2], np.split(step, 3)[::2], strict=True):
            idx = inc < 0
            if idx.any():
                alpha = min(alpha, 0.99 * min(-value[idx] / inc[idx]))
        while alpha > 1e-11:
            trial = y + alpha * step
            if (
                np.linalg.norm(coupled(trial, *args, jac=False))
                <= (1 - c.armijo * alpha) * norm
            ):
                y = trial
                break
            alpha /= 2
        else:
            break
    raise NewtonFailure(
        f"Planar surface transport stalled after {it} updates, norm {norm:g}"
    )


def budget(state, old, g, prev, c, sink, ma, r):
    """Signed film energy balance. Constant pins make the pressure test admissible."""
    h, p, u = state
    d = h - old[0]
    grid = g.grid
    i, j, B = grid.i, grid.j, grid.B
    w = g.dt * g.k
    dp = B.T @ p
    a = (h[i] + h[j]) / 2
    de = energy(h, g, c) - energy(old[0], prev, c)
    shape = energy(old[0], g, c) - energy(old[0], prev, c)
    increment = 0.5 * d @ (g.K @ d)
    diss = (w * mobility(h[i], h[j])[0]) @ (dp**2)
    swept = p @ ((g.M - g.oldM) @ old[0] + g.adv @ h)
    removal = g.dt * p @ (g.M @ sink)
    stress = dp @ (w * a * a * ma * (B.T @ u) / 2)
    raw = de + increment + diss - shape + swept + removal + stress
    rh, rp, _ = np.split(r, 3)
    chain = g.M.diagonal() @ (
        potential(h, c) - potential(old[0], c) + d * secant(h, old[0], c)[0]
    )
    defect = raw - p @ rh + d @ rp - chain
    return dict(
        dE=de,
        shape=shape,
        increment=increment,
        dissipation=diss,
        sweep=swept,
        evaporation_work=removal,
        surface_work=stress,
        raw=raw,
        defect=defect,
    )


def cycle(nx, ma, profile):
    b = replace(cases()["focal"], nx=nx, ny=nx * 2 // 3)
    grid = b.grid()
    x = b.nodes(grid.X, 0.0)
    s = grid.X[:, 1]
    h = 1 + (b.men - 1) * (s**20 + (1 - s) ** 20)
    prev = sealed(grid, x, x, b.dt)
    weights = prev.M.diagonal()
    if profile == "smooth":
        u = 1 + 0.1 * np.cos(2 * np.pi * s)
    elif profile == "spot":
        u = 1 + 0.1 * np.exp(-np.sum(x**2, axis=1) / (2 * b.sigma**2))
    else:
        raise ValueError(profile)
    u *= weights.sum() / (weights @ u)
    old = h, np.zeros_like(h), u
    m0, s0 = weights @ h, weights @ u
    loss = t = end = 0.0
    size = b.dt
    c = Params(A=b.A, precursor=0.05, pin=b.men, closed=True, tolerance=2e-9)
    rows = []
    for phase, duration in zip(
        ["closure", "pause", "opening", "hold"],
        [b.down, b.pause, b.up, b.hold],
        strict=True,
    ):
        end += duration
        while t < end:
            for retry in range(c.halvings + 1):
                target = min(t + size, end)
                if end - target < 1e-12:
                    target = end
                xx = b.nodes(grid.X, target)
                g = sealed(grid, x, xx, target - t)
                sink = (
                    b.E + b.spot * np.exp(-np.sum(xx**2, axis=1) / (2 * b.sigma**2))
                    if phase == "hold"
                    else np.zeros_like(h)
                )
                try:
                    state, it, r = advance(old, g, c, sink, ma)
                    break
                except NewtonFailure as exc:
                    if retry == c.halvings or g.dt < 1e-10:
                        raise NewtonFailure(
                            f"{phase} t={t:.16g}, failed dt={g.dt:.8g}, {retry} retries, last h={min(old[0]):.9g}: {exc}"
                        ) from exc
                    size = g.dt / 2
            h, p, u = state
            wt = g.M.diagonal()
            loss += g.dt * (wt @ sink)
            rows.append(
                dict(
                    t=target,
                    dt=g.dt,
                    phase=phase,
                    retries=retry,
                    iterations=it,
                    h_min=min(h),
                    c_min=min(u),
                    c_max=max(u),
                    film_error=abs(wt @ h + loss - m0),
                    surface_error=abs(wt @ u - s0),
                    **budget(state, old, g, prev, c, sink, ma, r),
                    **troughs(h, b),
                )
            )
            x, t, old, prev = xx, target, state, g
            size = min(b.dt, g.dt * 1.3)
    return rows
