"""Lumped potential, pressure and the backward-step discrete gradient."""

import numpy as np


def potential(h, c):
    r = c.precursor / h
    return c.A * c.precursor * (r**2 / 2 - r**3 / 3)


def pressure(h, c):
    r = c.precursor / h
    return c.A * (r**3 - r**4)


def secant(h, old, c):
    # Factor inverse-power differences before division to avoid cancellation.
    x, y = c.precursor / h, c.precursor / old
    q = x * y * ((x + y) / 2 - (x * x + x * y + y * y) / 3)
    dq = -x * y / h * ((2 * x + y) / 2 - (3 * x * x + 2 * x * y + y * y) / 3)
    # Taylor coefficients of the average of Pi(old+s*(h-old)), 0<=s<=1.
    z = (h - old) / old
    close = (abs(h - old) < 1e-10) & (abs(z) < 1e-3)
    a = y**3 - y**4
    b = (-3 * y**3 + 4 * y**4) / 2
    d = (6 * y**3 - 10 * y**4) / 3
    e = (-10 * y**3 + 20 * y**4) / 4
    return (
        c.A * np.where(close, a + z * (b + z * (d + z * e)), q),
        c.A * np.where(close, (b + z * (2 * d + 3 * z * e)) / old, dq),
    )
