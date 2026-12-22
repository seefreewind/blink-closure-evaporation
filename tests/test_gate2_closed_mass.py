import numpy as np

from thinfilm_ale.blink1d import closed_case, cycle


def test_closed():
    b = closed_case()
    r, _ = cycle(b)
    m = np.array([x["mass"] for x in r])
    L = np.array([x["L"] for x in r])
    assert np.isclose(L.min(), b.L0 * 0.1) and L[-1] == b.L0
    assert max(abs(m / m[0] - 1)) < 1e-12
    np.testing.assert_allclose([max(m / L), m[-1] / L[-1]], [10, 1])
