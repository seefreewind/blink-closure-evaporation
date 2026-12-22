import numpy as np

from thinfilm_ale.blink2d import cycle, metrics


def test_closed(blink_cases):
    b = blink_cases["closed"]
    rows, _ = cycle(b)
    m = metrics(rows)
    assert np.isclose(m["min_aperture"], 0.1) and rows[-1]["aperture"] == 1.0
    assert m["area_min"] > 0 and m["all_k_min"] >= 0
    assert m["max_relative_balance"] < 1e-12 and m["evaporated"] == 0
    assert m["max_pin_error"] < 1e-12 and m["min_h"] > 0
    assert len(m["checkpoint_conditions"]) == 4
    assert all(r["raw"] is None for r in rows)
