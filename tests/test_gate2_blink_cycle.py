import numpy as np

from thinfilm_ale.blink1d import Blink, cycle
from thinfilm_ale.marangoni import coupled
from thinfilm_ale.mesh1d import Mesh
from thinfilm_ale.params import Params


def test_cycle():
    b = Blink()
    rejected = []
    r, z = cycle(b, rejections=rejected)
    assert len(rejected) == sum(x["retries"] for x in r)
    assert np.isclose(r[-1]["t"], b.down + b.pause + b.up + b.hold)
    assert z[:, 0].min() > 0 and z[:, 2].min() >= 0
    np.testing.assert_allclose(z[:, 0, [0, -1]], b.men, atol=1e-12)
    assert r[0]["line"] is None
    assert any(
        x["phase"] == "hold"
        and x["line"] is not None
        and x["line"] < 0.8 * x["interior"]
        for x in r
    )
    assert all(np.isfinite(x["kmax"]) for x in r[1:])
    assert max(abs(x["cmass"] / r[0]["cmass"] - 1) for x in r) < 1e-12
    loss = np.cumsum([b.E * x["dt"] * x["L"] for x in r])
    np.testing.assert_allclose(
        [x["mass"] for x in r], r[0]["mass"] - loss, atol=1e-11, rtol=0
    )


def test_coupled_jacobian():
    b = Blink(n=10)
    h, p, c = b.initial()
    g = Mesh(b.n, 5.0, 4.9, 0.01)
    args = h, c, g, Params(pin=b.men, A=1.0, closed=True), b.E, b.Ma, b.Pe
    rng = np.random.default_rng(56)
    y = np.r_[h + 0.02, p + rng.random(len(p)), c]
    v = rng.normal(size=y.shape)
    eps = 1e-6
    _, J = coupled(y, *args)
    diff = (
        coupled(y + eps * v, *args, jac=False) - coupled(y - eps * v, *args, jac=False)
    ) / (2 * eps)
    np.testing.assert_allclose(J @ v, diff, atol=1e-8, rtol=1e-7)
