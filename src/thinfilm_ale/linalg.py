"""Diagonal Ruiz equilibration and paired sparse 1-norm condition estimates."""

from functools import lru_cache

import numpy as np
from scipy.sparse.linalg import splu

from .diagnostics import condition


def ruiz(J, rounds=10):
    A = J.tocsc(copy=True).astype(float)
    row = A.indices
    col = np.repeat(np.arange(A.shape[1]), np.diff(A.indptr))
    dr = np.ones(A.shape[0])
    dc = np.ones(A.shape[1])
    for _ in range(rounds):
        v = abs(A.data)
        r = np.zeros_like(dr)
        np.maximum.at(r, row, v)
        if np.any(np.diff(A.indptr) == 0) or np.any(r == 0):
            raise ArithmeticError("empty Jacobian row or column")
        c = np.maximum.reduceat(v, A.indptr[:-1])
        if np.any(c == 0):
            raise ArithmeticError("zero Jacobian column")
        r = 1 / np.sqrt(r)
        c = 1 / np.sqrt(c)
        A.data *= r[row] * c[col]
        dr *= r
        dc *= c
    return A, dr, dc


@lru_cache(maxsize=8)
def blink_basis(n):
    # Replace the first balance by its block sum, and represent p by
    # its left trace and offsets from that trace. Both maps are invertible.
    from scipy.sparse import eye

    L = eye(3 * n, format="lil")
    R = eye(3 * n, format="lil")
    L[0, :n] = 1
    L[2 * n, 2 * n :] = 1
    R[n : 2 * n, n] = 1
    return L.tocsc(), R.tocsc()


def linear_step(J, r, scaled=True, blink=False, compute_cond=True):
    if scaled and not compute_cond:
        if blink:
            raise ValueError("fast path is for two-field systems")
        A, dr, dc = ruiz(J)
        return dc * splu(A).solve(-dr * r), None, None
    raw = splu(J)
    k = condition(J, raw)
    if not scaled:
        return raw.solve(-r), k, None
    if blink:
        L, R = blink_basis(len(r) // 3)
        J = L @ J @ R
        r = L @ r
    A, dr, dc = ruiz(J)
    lu = splu(A)
    ks = condition(A, lu)
    if not np.isfinite(k + ks):
        raise ArithmeticError("nonfinite condition estimate")
    x = dc * lu.solve(-dr * r)
    return (R @ x if blink else x), k, ks
