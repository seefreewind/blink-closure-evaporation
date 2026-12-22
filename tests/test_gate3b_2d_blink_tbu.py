import numpy as np
import pytest

from thinfilm_ale.blink2d import cycle, metrics


@pytest.mark.parametrize("case", ["uniform", "focal", "fine"])
def test_blink(case, blink_cases):
    b = blink_cases[case]
    rows, snaps = cycle(b)
    m = metrics(rows)
    assert np.isclose(m["end"], b.down + b.pause + b.up + b.hold)
    assert m["area_min"] > 0 and m["all_k_min"] >= 0 and m["max_negative_fraction"] == 0
    assert m["min_h"] > 0 and m["max_pin_error"] < 1e-12
    assert m["max_balance"] < 1e-11 and m["evaporated"] > 0
    assert all(r["evaporated"] == 0 for r in rows if r["phase"] != "hold")
    assert m["visible"]
    if b.spot:
        x, h, _, _ = snaps["hold"]
        assert np.linalg.norm(x[h.argmin()]) < 1e-12
        assert m["center_is_min"] and m["focal"] < 0.1
    else:
        assert m["black_line"] < 0.8 * m["black_center"]
