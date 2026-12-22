import numpy as np

from thinfilm_ale.benchmarks import mms
from thinfilm_ale.solver1d import Mesh, Params, system


def test_order():
    e = [mms(n)["L2"] for n in (32, 64, 128, 256)]
    assert min(-np.diff(np.log2(e))) >= 1.9


def test_jacobian():
    rng = np.random.default_rng(329)
    h = 0.1 + rng.random(12)
    p = rng.normal(size=12)
    v, u = rng.normal(size=(2, 12))
    for baseline in [True, False]:
        for L in [0.9, 1.1]:
            args = (
                h * 0.9,
                Mesh(11, 1.0, L, 0.002),
                Params(A=0.7, baseline=baseline),
                0.5,
                h**2,
            )
            _, J = system(h, p, *args)

            def residual(t, args=args):
                return system(h + t * v, p + t * u, *args, jac=False)

            eps = 1e-6
            np.testing.assert_allclose(
                J @ np.r_[v, u],
                (residual(eps) - residual(-eps)) / (2 * eps),
                atol=1e-8,
                rtol=1e-8,
            )
