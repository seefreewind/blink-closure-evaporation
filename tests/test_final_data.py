"""Independent checks on reported additional experiments, without rerunning production."""

import csv
import json
from pathlib import Path

import numpy as np

from thinfilm_ale.blink2d import metrics

ROOT = Path(__file__).resolve().parents[1] / "results"
OUT = ROOT / "phase6"


def rows(file):
    with file.open() as stream:
        return [
            {k: (x if k == "phase" else float(x) if x else None) for k, x in r.items()}
            for r in csv.DictReader(stream)
        ]


def test_time_grid_and_percentages():
    shared = []
    for n in [96, 192]:
        v = metrics(rows(ROOT / f"gate3c/fine{n}.csv"))
        changes = []
        for d in [2, 4, 8] if n == 96 else [2]:
            r = rows(OUT / f"time_{n}_{d}.csv")
            next_v = metrics(r)
            m = json.loads((OUT / f"time_{n}_{d}.json").read_text())["metrics"]
            for k in [
                "focal",
                "black_line",
                "min_h",
                "max_balance",
                "max_gcl",
                "steps",
                "halvings",
                "max_iterations",
            ]:
                assert m[k] == next_v[k]
            assert next_v["focal"] > 0.05 and next_v["max_balance"] < 1e-11
            assert next_v["halvings"] == 0 and next_v["all_k_min"] >= 0
            assert next_v["dt_max"] <= 0.015 / d + 1e-12
            if d == 2:
                shared.append(r)
            changes.append(round(100 * abs(v["focal"] / next_v["focal"] - 1), 2))
            v = next_v
        assert changes == ([8.24, 4.36, 2.24] if n == 96 else [7.66])
    a, b = shared
    assert [r["t"] for r in a] == [r["t"] for r in b]
    for key, percent in [("focal", 8.24), ("black_line", 0.37)]:
        assert round(100 * abs(metrics(a)[key] / metrics(b)[key] - 1), 2) == percent


def test_surface_records():
    for n in [30, 60]:
        for shape in ["smooth", "spot"]:
            for ma in [0, 0.005, 0.05]:
                run = rows(OUT / f"surface_{n}_{shape}_{ma:g}.csv")
                assert len(run) == 104
                assert (ma * max(x["c_max"] for x in run) < 1) == (ma < 0.05)
                for x in run:
                    assert min(x["h_min"], x["c_min"]) > 0
                    assert max(x["film_error"], x["surface_error"]) < 1e-11
                    raw = (
                        x["dE"]
                        + x["increment"]
                        + x["dissipation"]
                        - x["shape"]
                        + x["sweep"]
                        + x["surface_work"]
                        + x["evaporation_work"]
                    )
                    assert abs(raw - x["raw"]) < 1e-11 and abs(x["defect"]) < 1e-10
                    assert abs(x["raw"]) < 3.1e-9
    assert "stalled" in (OUT / "pilot_30.txt").read_text()


def test_curvature_energy():
    for series in json.loads((OUT / "curvature.json").read_text()).values():
        assert len(series) == 20
        for row in series:
            assert 0 < row["minimum"] < 0.05 * 4 / 3 < row["maximum"]
            assert row["dE"] < 0 and abs(row["defect"]) < 3e-15


def test_controls_replicates():
    t = json.loads((OUT / "timing.json").read_text())
    for n in [30, 60]:
        r = [x for x in t["blink"] if x["nx"] == n]
        assert len(r) == 4 and all(x["seconds"] > 0 for x in r)
        ref = rows(OUT / f"surface_{n}_smooth_0.csv")
        np.testing.assert_allclose(
            [x["focus"] for x in r], ref[-1]["center"], rtol=1e-6, atol=1e-9
        )
