import numpy as np

from thinfilm_ale.blink1d import energy_case
from thinfilm_ale.disjoining import potential, pressure, secant
from thinfilm_ale.params import Params


def test_secant():
    c = Params(A=8, precursor=0.05)
    x = np.array([0.042, 0.065, 0.09, 0.1, 0.15])
    y = np.array([0.048, 0.065, 0.09000000001, 0.12, 0.11])
    q, dq = secant(y, x, c)
    np.testing.assert_allclose(
        q * (y - x), potential(x, c) - potential(y, c), atol=1e-15
    )
    np.testing.assert_allclose(secant(x, x, c)[0], pressure(x, c))
    eps = 1e-7
    np.testing.assert_allclose(
        dq, (secant(y + eps, x, c)[0] - secant(y - eps, x, c)[0]) / (2 * eps), rtol=1e-7
    )


def test_energy():
    r = energy_case()
    assert r[0]["minimum"] == 0.1 and r[-1]["t"] == 0.1
    assert max(np.diff([x["energy"] for x in r])) <= 1e-12
    assert min(x["minimum"] for x in r) > 0
    assert max(abs(x["balance"]) for x in r) < 1e-12
