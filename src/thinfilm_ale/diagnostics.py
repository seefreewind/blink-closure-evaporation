import numpy as np

from .disjoining import potential
from .mesh1d import weights


def gcl(mesh):
    # Integration by parts includes the moving right endpoint.
    return np.max(
        abs(mesh.swept / mesh.dt - np.diff(np.r_[0.0, mesh.speed, mesh.w[-1]]))
    )


def measures(h, L, c):
    v = weights(len(h) - 1, L)
    grad = np.diff(h)
    E = 0.5 * (grad @ grad) * (len(h) - 1) / L
    if c.A:
        E += v @ potential(h, c)
    return dict(
        mass=v @ h,
        energy=E,
        entropy=v @ (0.5 / h) if min(h) > 0 else None,
        minimum=h.min(),
    )


def condition(J, lu):
    """Deterministic Hager lower estimate of kappa_1 with reused sparse LU."""
    n = J.shape[0]
    x = np.full(n, 1 / n)
    best = 0.0
    for _ in range(5):
        y = lu.solve(x)
        best = max(best, np.linalg.norm(y, 1))
        z = lu.solve(np.where(y >= 0, 1.0, -1.0), trans="T")
        i = np.argmax(abs(z))
        if abs(z[i]) <= z @ x:
            break
        x.fill(0)
        x[i] = 1
    return float(abs(J).sum(axis=0).max()) * best


def black_line(h, L):
    """Strict two-sided minimum in either outer quarter below central mean."""
    n = len(h) - 1
    interior = h[3 * n // 8 : 5 * n // 8 + 1].mean()
    i = (
        np.flatnonzero((h[1:-1] < h[:-2]) & (h[1:-1] < h[2:]) & (h[1:-1] < interior))
        + 1
    )
    i = i[np.minimum(i, n - i) <= n / 4]
    if not len(i):
        return dict(line=None, x_line=None, interior=interior)
    k = i[np.argmin(h[i])]
    return dict(line=h[k], x_line=k * L / n, interior=interior)
