"""P1 triangles with median-dual space-time face integrals."""

import numpy as np
from scipy.sparse import coo_matrix, diags


def cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


class Grid:
    def __init__(self, nx, ny=None, Lx=1.0, Ly=1.0, flip=None):
        ny = ny or nx
        self.X = np.stack(
            np.meshgrid(np.linspace(0, Lx, nx + 1), np.linspace(0, Ly, ny + 1)), axis=-1
        ).reshape(-1, 2)
        v = np.arange(len(self.X)).reshape(ny + 1, nx + 1)
        a, b, c, d = [
            x.ravel() for x in [v[:-1, :-1], v[:-1, 1:], v[1:, :-1], v[1:, 1:]]
        ]
        self.tri = np.vstack([np.c_[a, b, d], np.c_[a, d, c]])
        if flip is not None:
            choice = np.tile(flip.ravel(), 2)
            self.tri[choice] = np.vstack([np.c_[a, b, c], np.c_[b, d, c]])[choice]
        self.u = self.tri.ravel()
        self.v = np.roll(self.tri, -1, axis=1).ravel()
        self.op = np.roll(self.tri, 1, axis=1).ravel()
        edges = np.sort(np.c_[self.u, self.v], axis=1)
        e, idx, count = np.unique(
            edges, axis=0, return_inverse=True, return_counts=True
        )
        self.i, self.j = e.T
        self.idx = idx.ravel()
        self.interior = count == 2
        self.bound = count[self.idx] == 1
        self.sign = np.sign(self.v - self.u)
        self.B = coo_matrix(
            (
                np.tile([1.0, -1.0], len(e)),
                (e.ravel(), np.repeat(np.arange(len(e)), 2)),
            ),
            shape=(len(self.X), len(e)),
        ).tocsr()

    def areas(self, x):
        a, b, c = x[self.tri].transpose(1, 0, 2)
        area = cross(b - a, c - a) / 2
        if np.any(area <= 0):
            raise ValueError("inverted element")
        return area

    def mass(self, area, consistent):
        m = np.bincount(self.u, np.repeat(area / 3, 3))
        if not consistent:
            return diags(m, format="csr")
        off = coo_matrix(
            (np.repeat(area / 12, 3), (self.u, self.v)), shape=(len(m), len(m))
        ).tocsr()
        return diags(m / 2) + off + off.T


class Geometry:
    def __init__(self, grid, old, new, dt, consistent=False):
        self.grid = grid
        self.dt = dt
        self.mid = (old + new) / 2
        self.velocity = (new - old) / dt
        self.area = area = grid.areas(new)
        self.M = grid.mass(area, consistent)
        self.oldM = grid.mass(grid.areas(old), consistent)
        u, v, o = grid.u, grid.v, grid.op
        cot = np.sum((new[u] - new[o]) * (new[v] - new[o]), axis=1) / np.repeat(
            4 * area, 3
        )
        k = np.bincount(grid.idx, cot)
        self.raw_k = k
        if min(k) < -1e-12:
            raise ValueError("non-Delaunay geometry: negative edge stiffness")
        self.k = np.maximum(k, 0.0)
        self.K = grid.B @ diags(self.k) @ grid.B.T
        # Exact time integral: both tangent and pointwise mesh displacement
        # are affine on a moving segment. Evaluate the tangent at mid-time.
        x = self.mid
        q = new - old
        center = (x[u] + x[v] + x[o]) / 3
        mean_q = ((q[u] + q[v]) / 2 + (q[u] + q[v] + q[o]) / 3) / 2
        swept = cross(mean_q, center - (x[u] + x[v]) / 2)
        f = np.bincount(grid.idx, -grid.sign * swept)
        self.flux = f
        a, b = u[grid.bound], v[grid.bound]
        tangent = (x[b] - x[a]) / 2
        self.boundary = np.zeros(len(x))
        for i, j in [(a, b), (b, a)]:
            np.add.at(self.boundary, i, -cross((3 * q[i] + q[j]) / 4, tangent))
        one = np.ones(len(x))
        self.gcl = (
            max(abs(self.M @ one - self.oldM @ one + grid.B @ f + self.boundary)) / dt
        )
        self.adv = grid.B @ self.edge(np.maximum(f, 0), np.minimum(f, 0)) + diags(
            self.boundary
        )

    def edge(self, left, right):
        return coo_matrix(
            (
                np.column_stack([left, right]).ravel(),
                (
                    np.repeat(np.arange(len(left)), 2),
                    np.column_stack([self.grid.i, self.grid.j]).ravel(),
                ),
            ),
            shape=self.grid.B.T.shape,
        ).tocsr()
