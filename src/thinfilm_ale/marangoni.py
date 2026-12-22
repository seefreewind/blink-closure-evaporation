"""Fully implicit ALE surface transport with a semismooth upwind Jacobian."""

import numpy as np
from scipy.sparse import bmat, diags, vstack

from .solver1d import div, edge, system


def coupled(y, old, c0, g, params, E, Ma, Pe, jac=True):
    h, p, c = np.split(y, 3)
    film = system(h, p, old, g, params, -E, 1 - Ma * c, jac)
    d = g.dx
    a = (h[1:] + h[:-1]) / 2
    dp = np.diff(p) / d
    ds = -Ma * np.diff(c) / d
    v = -0.5 * a * a * dp + a * ds - g.speed
    donor = np.where(v >= 0, c[:-1], c[1:])
    rc = (
        g.mass * (c - c0) + g.swept * c0 + g.dt * div(v * donor - np.diff(c) / (Pe * d))
    )
    if not jac:
        return np.r_[film, rc]
    rf, F = film
    hc = g.dt * Ma * a * a / (2 * d)
    ch = g.dt * donor * (ds - a * dp) / 2
    cp = g.dt * donor * a * a / (2 * d)
    diff = (1 / Pe + Ma * a * donor) / d
    cc = diags(g.mass) + g.dt * edge(np.maximum(v, 0) + diff, np.minimum(v, 0) - diff)
    cross = vstack([edge(hc, -hc), diags(np.zeros_like(c))])
    from scipy.sparse import hstack

    J = bmat([[F, cross], [hstack([edge(ch, ch), edge(cp, -cp)]), cc]], format="csc")
    return np.r_[rf, rc], J
