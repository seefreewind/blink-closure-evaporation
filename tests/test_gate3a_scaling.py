import numpy as np
from scipy.sparse import csc_matrix

from thinfilm_ale.linalg import linear_step
from thinfilm_ale.scaling import replay


def test_linear_step():
    rng = np.random.default_rng(24)
    A = csc_matrix(rng.normal(size=(12, 12)) + 5 * np.eye(12))
    r = rng.normal(size=12)
    for blink in (False, True):
        x, _, _ = linear_step(A, r, blink=blink)
        np.testing.assert_allclose(A @ x, -r, atol=1e-13)


def test_refined():
    rows = replay()
    assert max(x["raw"] for x in rows) > 3.1e10
    assert max(x["scaled"] for x in rows) < 3.1e8
    a, b = [min(x[k] for x in rows if x[k] is not None) for k in ("line", "reference")]
    assert abs(a - b) < 1e-10
