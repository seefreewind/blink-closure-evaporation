"""Backward Euler in conservative ALE form. Physical flux and slope vanish at endpoints."""

import numpy as np
from scipy.sparse import bmat, diags
from scipy.sparse.linalg import spsolve

from .disjoining import secant
from .mesh1d import Mesh
from .mobility import mobility
from .params import Params


def div(f):
    return np.diff(np.r_[0.0, f, 0.0])


def edge(a, b):
    """Jacobian of div(F) for left/right derivatives a,b."""
    return diags([-a, np.r_[a, 0.0] - np.r_[0.0, b], b], [-1, 0, 1])


def system(h, p, old, g, c, load=0.0, sigma=0.0, jac=True):
    # load is a prescribed source minus evaporation at t_new
    d = g.dx
    a, b = h[:-1], h[1:]
    m, ma, mb = mobility(a, b, c.use_arithmetic)
    dp = c.pressure_sign * np.diff(p) / d
    ds = np.diff(np.broadcast_to(sigma, h.shape)) / d
    left = np.maximum(-g.speed, 0.0)
    right = np.minimum(-g.speed, 0.0)
    flux = m * dp + (a + b) ** 2 * ds / 8 + left * a + right * b
    boundary = np.zeros_like(h)
    boundary[-1] = 0.0 if c.closed else -g.w[-1]
    # M_new h - M_old old, arranged to avoid cancellation.
    time = g.mass * (h - old) + g.swept * old
    if c.consistent:
        time += div(np.diff((g.new * h - g.old * old) / (6 * g.n)))
    rh = time + g.dt * (div(flux) + boundary * h - g.mass * load)
    pi = dpi = 0.0
    if c.A:
        pi, dpi = secant(h, old, c)
    rp = g.mass * (p + pi) + div(np.diff(h) / d)
    if c.consistent:
        rp += div(np.diff(p + pi) * d / 6)
    # Pin via the pressure relation, retaining both endpoint mass balances.
    if c.pin is not None:
        rp[[0, -1]] = h[[0, -1]] - c.pin
    residual = np.r_[rh, rp]
    if not jac:
        return residual
    unit = np.ones_like(a)
    M = diags(g.mass)
    if c.consistent:
        M = M + edge(-unit * d / 6, unit * d / 6)
    dh = edge(ma * dp + (a + b) * ds / 4 + left, mb * dp + (a + b) * ds / 4 + right)
    q = c.pressure_sign * m / d
    ph = edge(-unit / d, unit / d) + M @ diags(np.broadcast_to(dpi, h.shape))
    pp = M
    if c.pin is not None:
        mask = np.ones_like(h)
        mask[[0, -1]] = 0
        ph = diags(mask) @ ph + diags(1 - mask)
        pp = diags(mask) @ M
    return residual, bmat(
        [
            [M + g.dt * (dh + diags(boundary)), g.dt * edge(-q, q)],
            [ph, pp],
        ],
        format="csc",
    )


class NewtonFailure(RuntimeError):
    pass


DEFAULT = Params()


def step(old, p, g, c=DEFAULT, load=0.0, sigma=0.0):
    h = old.copy()
    args = old, g, c, load, sigma
    for i in range(c.iterations + 1):
        r, J = system(h, p, *args)
        norm = np.linalg.norm(r)
        if norm <= c.tolerance:
            return h, p, i
        if i == c.iterations:
            break
        dh, dp = np.split(spsolve(J, -r), 2)
        alpha = 1.0
        if c.protected and np.any(dh < 0):
            mask = dh < 0
            alpha = min(alpha, 0.99 * np.min(-h[mask] / dh[mask]))
        while alpha > 1e-12:
            u, v = h + alpha * dh, p + alpha * dp
            if (not c.protected or u.min() > 0) and np.linalg.norm(
                system(u, v, *args, jac=False)
            ) <= (1 - c.armijo * alpha) * norm:
                h, p = u, v
                break
            alpha *= 0.5
        else:
            break
    raise NewtonFailure(f"Newton stalled at iteration {i}, residual {norm:g}")


def evolve(
    h, L, end, dt, c=DEFAULT, source=lambda s, t: 0.0, surface=lambda s, t: 0.0, p=None
):
    """Yield accepted states, number of Newton updates and retries per step."""
    h = np.array(h, dtype=float)
    if h.min() <= 0 or dt <= 0:
        raise ValueError("positive initial film and time step required")
    if p is None:
        p = np.zeros_like(h)
    t = 0.0
    size = dt
    while t < end:
        for retry in range(c.halvings + 1):
            target = min(end, t + size)
            if end - target < 1e-13 * end:
                target = end
            g = Mesh(len(h) - 1, L(t), L(target), target - t)
            try:
                h, p, it = step(h, p, g, c, source(g.s, target), surface(g.s, target))
                break
            except NewtonFailure:
                if retry == c.halvings:
                    raise
                size *= 0.5
        t = target
        yield t, h, p, g, it, retry
        if h.min() <= 0:
            return
        size = min(dt, size * 1.25)
