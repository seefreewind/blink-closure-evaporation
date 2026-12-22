import numpy as np

from thinfilm_ale.gate3a import mms


def test_convergence():
    errors = [mms(n)[1] for n in (8, 16, 32)]
    assert min(-np.diff(np.log2(errors))) >= 1.9
