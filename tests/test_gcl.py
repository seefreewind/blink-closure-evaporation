import numpy as np

from thinfilm_ale.benchmarks import free_stream
from thinfilm_ale.solver1d import Mesh, Params, system


def test_free_stream():
    rows = free_stream()
    assert len(rows) == 200
    for key in ("error", "balance", "gcl"):
        assert max(r[key] for r in rows) < 1e-13
    assert abs(max(r["drift"] for r in rows) - 0.6) < 1e-13
    assert rows[-1]["drift"] < 1e-13


def test_raw_residual():
    for a, b in [(1, 0.4), (0.4, 1)]:
        h = np.ones(33)
        r = system(h, h * 0, h, Mesh(32, a, b, 0.01), Params(), jac=False)
        assert max(abs(r)) < 1e-15
