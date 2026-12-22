"""Check the exchange law against geometric areas independent of mass residuals."""

import pytest

from thinfilm_ale.blink2d import cycle
from thinfilm_ale.palpebral2d import Eye


@pytest.mark.parametrize("b", [0.0, 0.5, 1.0])
def test_exchange_roundtrip(b):
    eye = Eye(
        nx=12, ny=8, gap=0.7, down=0.01, pause=0.003, up=0.021, dt=0.001, hold=0.0
    )
    grid = eye.grid()
    area = grid.areas(eye.nodes(grid.X, 0)).sum()
    rows, _ = cycle(eye, False, False, exchange=b)
    for row in rows:
        expected = b * area * (1 - row["aperture"])
        assert abs(row["mass"] - row["mass0"] + expected) < 1e-9
        assert abs(row.get("net_export", 0) - expected) < 1e-9
        assert row["minimum"] > 0 and row["pin_error"] < 1e-9
    assert abs(rows[-1]["mass"] - rows[0]["mass0"]) < 1e-9
