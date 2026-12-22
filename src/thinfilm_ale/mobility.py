import numpy as np


def mobility(a, b, baseline=False):
    """Return edge mobility and its two nodal derivatives."""
    if baseline:
        return (a**3 + b**3) / 2, 1.5 * a**2, 1.5 * b**2
    # Phi'(b)-Phi'(a)=(b-a)(a+b)/(2a^2 b^2), so cancel b-a.
    near = np.abs(a - b) < 1e-12
    m = 2 * a * a * b * b / (a + b)
    return (
        np.where(near, a**3, m),
        np.where(near, 3 * a * a, m * (2 / a - 1 / (a + b))),
        np.where(near, 0.0, m * (2 / b - 1 / (a + b))),
    )
