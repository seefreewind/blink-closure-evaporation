"""Check all production levels against the signed-off CSVs without time stepping."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from thinfilm_ale.blink2d import metrics

DATA = Path(__file__).resolve().parents[1] / "results"


def read_checked(path):
    entries = dict(
        line.split("  ")[::-1]
        for line in (path.parent / "manifest.sha256").read_text().splitlines()
    )
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entries[path.name]
    return path.read_text()


def test_mesh_archive():
    data = json.loads(read_checked(DATA / "gate3c/gate3c_summary.json"))
    levels = data["levels"]
    files = [
        "gate3b/focal.csv",
        "gate3b/fine.csv",
        "gate3c/fine96.csv",
        "gate3c/fine192.csv",
    ]
    prev = None
    for level, file in zip(levels, files, strict=True):
        rows = list(csv.DictReader(read_checked(DATA / file).splitlines()))
        numeric = [
            {
                key: (v if key == "phase" else float(v) if v else None)
                for key, v in row.items()
            }
            for row in rows
        ]
        calc = metrics(numeric)
        for k, v in calc.items():
            assert level[k] == v, k
        assert level["min_h"] > 0 and level["max_balance"] < 1e-11
        assert (
            level["area_min"] > 0
            and level["all_k_min"] >= 0
            and level["nonnegative_pct"] == 100
        )
        assert level["center_is_min"] and level["visible"]
        assert len([r for r in numeric if r["condition"] is not None]) == 4
        assert all(r["raw"] is None and r["scaled"] is None for r in numeric)
        assert all(np.isfinite(list(level["checkpoint_conditions"].values())))
        if prev:
            for key in ("focal", "black_line"):
                assert (
                    level[key + "_change"] == abs(level[key] - prev[key]) / level[key]
                )
            assert (
                level["factor"] == level["seconds_per_step"] / prev["seconds_per_step"]
            )
            assert level["nx"] == prev["nx"] * 2 and level["ny"] == prev["ny"] * 2
        prev = level
    assert levels[-1]["mesh_inversions"] == 0
    assert data["below_10_percent"] == (prev["focal_change"] < 0.1)
    assert data["black_line_below_10_percent"] == (prev["black_line_change"] < 0.1)
