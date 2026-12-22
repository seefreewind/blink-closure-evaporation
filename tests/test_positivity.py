import numpy as np

from thinfilm_ale.benchmarks import stress
from thinfilm_ale.mobility import mobility


def test_mobility():
    a = np.array([0.01, 0.3, 1.0, 4.0])
    b = a[::-1]
    m = mobility(a, b)[0]
    np.testing.assert_allclose(m, (b - a) / (-0.5 / b**2 + 0.5 / a**2), rtol=1e-14)
    np.testing.assert_array_equal(mobility(a, a + 1e-13)[0], a**3)


def test_stress():
    r = stress()
    assert r[0]["minimum"] == 0.05 and r[-1]["t"] == 1.6e-6
    assert all(x["minimum"] > 0 and not x["retries"] for x in r)
    assert stress(True)[-1]["minimum"] < 0


def test_energy():
    for sign in [-1, 1]:
        d = np.diff([x["energy"] for x in stress(energy=True, sign=sign)])
        assert d.max() <= 1e-12 if sign == -1 else d.min() > 0
