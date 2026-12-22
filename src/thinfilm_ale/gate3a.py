"""Gate 3A benchmark definitions."""

import numpy as np

from .mesh2d import Grid
from .params import Params
from .solver2d import evolve


def vertical(x, L):
    return x * np.array([1.0, L])


def free_stream(n=16):
    grid = Grid(n)

    def mapping(x, t):
        # Concave roof with decreasing height, compatible with the chosen diagonal.
        return np.c_[
            x[:, 0], x[:, 1] * (1 - 0.5 * np.sin(np.pi * t) * (1 + 0.1 * x[:, 0] ** 2))
        ]

    runs = []
    for row, h, _ in evolve(grid, mapping, np.ones(len(grid.X)), 0.01, 1.0):
        row["error"] = max(abs(h - 1))
        runs.append(row)
    return runs


def length(t):
    return 1 + 0.3 * np.sin(2 * np.pi * t)


def exact(x, t):
    return 1 + 0.25 * np.cos(2 * np.pi * x[..., 0]) * np.cos(
        2 * np.pi * x[..., 1] / length(t)
    ) * np.exp(-0.5 * t)


def forcing(x, t):
    a = 2 * np.pi
    b = a / length(t)
    k = a * a + b * b
    X, Y = x[:, 0] * a, x[:, 1] * b
    h = exact(x, t)
    amp = 0.25 * np.exp(-0.5 * t)
    hx = -amp * a * np.sin(X) * np.cos(Y)
    hy = -amp * b * np.cos(X) * np.sin(Y)
    return (
        -0.5 * (h - 1)
        - 0.6 * np.pi * np.cos(a * t) * x[:, 1] / length(t) * hy
        - 3 * k * h * h * (hx * hx + hy * hy)
        + k * k * h**3 * (h - 1)
    )


def error(grid, x, h, t):
    # Tensor Gauss after the Duffy map to each triangle.
    s, w = np.polynomial.legendre.leggauss(5)
    a, b = np.meshgrid((s + 1) / 2, (s + 1) / 2)
    phi = np.stack([1 - a, a * (1 - b), a * b], axis=-1).reshape(-1, 3)
    xy = phi @ x[grid.tri]
    diff = h[grid.tri] @ phi.T - exact(xy, t)
    return np.sqrt(grid.areas(x) @ (diff**2 @ ((a * np.outer(w, w) / 2).ravel())))


def mms(n, dt=5e-5, end=0.0005):
    grid = Grid(n)
    rows = []
    for result in evolve(
        grid, lambda X, t: vertical(X, length(t)), exact(grid.X, 0), dt, end, forcing
    ):
        rows.append(result[0])
    _, h, x = result
    return rows, error(grid, x, h, end)


def energy_case(n=16):
    grid = Grid(n)
    h = 0.14 + 0.04 * np.cos(2 * np.pi * grid.X).prod(axis=1)
    return [
        row
        for row, _, _ in evolve(
            grid,
            lambda x, t: x,
            h,
            0.001,
            0.02,
            c=Params(A=8.0, precursor=0.05, tolerance=1e-14),
        )
    ]


def focal(baseline=False, n=24):
    grid = Grid(n)

    def L(t):
        return 1 - 0.02 * np.sin(np.pi * t / 3.2e-6)

    def radius(x, t):
        return (x[:, 0] - 0.5) ** 2 + (x[:, 1] - 0.5 * L(t)) ** 2

    h = 0.05 + 0.15 * (1 - np.exp(-radius(grid.X, 0) / 0.12**2))

    def source(x, t):
        return -24000 * np.exp(-radius(x, t) / 0.025**2)

    rows = []
    for result in evolve(
        grid,
        lambda x, t: vertical(x, L(t)),
        h,
        1e-7,
        1.6e-6,
        source,
        Params(baseline=baseline, tolerance=1e-14),
    ):
        rows.append(result[0])
    _, u, x = result
    return rows, u, x
