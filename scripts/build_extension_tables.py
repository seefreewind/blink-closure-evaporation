"""Regenerate the new paper tables and validate archived paired comparisons."""

import csv
import json
import statistics

import numpy as np
from build_revised_assets import PAPER, sci, table
from run_gate3c_ext import verify

from thinfilm_ale.blink2d import metrics

ROOT = PAPER.parents[1] / "results"
folder = ROOT / "phase6"


def read(path):
    with path.open() as f:
        return [
            {k: (x if k == "phase" else float(x) if x else None) for k, x in r.items()}
            for r in csv.DictReader(f)
        ]


def temporal():
    archive = ROOT / "gate3c"
    verify(archive)
    levels = json.loads((archive / "gate3c_summary.json").read_text())["levels"]
    rows = []
    arrays = {}
    for nx in (96, 192):
        base = next(item for item in levels if item["nx"] == nx)
        last = None
        for div in [1, 2, 4, 8] if nx == 96 else [1, 2]:
            path = (
                archive / f"fine{nx}.csv"
                if div == 1
                else folder / f"time_{nx}_{div}.csv"
            )
            data = read(path)
            v = metrics(data)
            if div == 1:
                recorded = base
            else:
                report = json.loads(path.with_suffix(".json").read_text())
                assert report["parameters"] == dict(base["parameters"], dt=0.015 / div)
                recorded = report["metrics"]
            for k in (
                "steps",
                "focal",
                "black_line",
                "max_balance",
                "max_iterations",
                "halvings",
                "max_gcl",
            ):
                assert v[k] == recorded[k], (path, k)
            assert (
                v["min_h"] > 0
                and v["area_min"] > 0
                and v["all_k_min"] >= 0
                and v["max_balance"] < 1e-11
            )
            assert np.isclose(v["end"], 1.55)
            if div == 2:
                arrays[nx] = np.array([x["t"] for x in data])

            def change(k, v=v, last=last):
                return (
                    "--" if last is None else f"{100 * abs(v[k] - last[k]) / v[k]:.2f}"
                )

            rows.append(
                [
                    str(nx),
                    f"{0.015 / div:g}",
                    v["steps"],
                    f"{v['focal']:.5f}",
                    change("focal"),
                    f"{v['black_line']:.5f}",
                    change("black_line"),
                    str(int(v["max_iterations"])),
                ]
            )
            print(
                "temporal",
                rows[-1],
                v["black_time"],
                v["focal_time"],
                v["max_balance"],
                v["halvings"],
            )
            last = v
    np.testing.assert_array_equal(arrays[96], arrays[192])
    table(
        "tab5_temporal",
        "Time refinement at fixed spatial resolution under focal evaporation.",
        [
            (
                [
                    "$N_x$",
                    r"$\Delta t_{\max}$",
                    "Steps",
                    r"$h_{\rm focus}$",
                    r"$\delta_f$",
                    r"$h_{\rm line}$",
                    r"$\delta_l$",
                    r"$I_{\max}$",
                ],
                rows,
            )
        ],
        r"$N_y=2N_x/3$. Each $\delta$ is the absolute change in percent from the preceding row at the same resolution, divided by the new minimum. $I_{\max}$ is the largest Newton count. Steps end exactly at phase boundaries.",
    )


def controls():
    trials = json.loads((folder / "comparisons.json").read_text())
    data = {(x["case"], x["dimension"], x["mode"]): x for x in trials}
    assert len(data) == len(trials) == 48
    timed = json.loads((folder / "timing.json").read_text())
    rows = []
    for idx in range(8):
        key = f"{idx:03b}"
        row = [key]
        for dim in (1, 2):
            arm = data["stress", dim, key]
            if arm["status"] == "stalled":
                assert arm["steps"] == 15 and arm["attempt"] == 16
                row.append("Stall")
            else:
                assert arm["steps"] == 16
                row.append("$" + f"{arm['minimum']:.6f}" + "$")
            for case in ["smooth", "decay"]:
                assert data[case, dim, key]["status"] == "positive"
        for dim in (1, 2):
            row.append(sci(data["smooth", dim, key]["L2"]))
        for dim in (1, 2):
            times = [
                x
                for x in timed["smooth"]
                if x["dim"] == dim and x["mode"] == key and x["rep"]
            ]
            assert len(times) == 3
            np.testing.assert_allclose(
                [x["error"] for x in times],
                data["smooth", dim, key]["L2"],
                rtol=1e-9,
                atol=0,
            )
            row.append(f"{statistics.median(x['seconds'] * 1000 for x in times):.1f}")
        rows.append(row)
    for dim in [1, 2]:
        for key in ["000", "010", "100", "110"]:
            print(dim, key, data["smooth", dim, key]["L2"])
    for nx in [30, 60]:
        tt = [x["seconds"] * 1000 for x in timed["blink"] if x["nx"] == nx and x["rep"]]
        assert len(tt) == 3
        print("timing", nx, sorted(tt))
    print(
        "decay",
        max(x["max_dE"] for x in trials if x["case"] == "decay"),
        max(x["max_defect"] for x in trials if x["case"] == "decay"),
    )
    table(
        "tab6_controls",
        "Fixed-step comparison of eight variants in one and two dimensions.",
        [(["LEP", "$h_1$", "$h_2$", "$e_1$", "$e_2$", "$T_1$", "$T_2$"], rows)],
        r"The three bits enable mass lumping (L), entropy mobility (E) and positivity damping (P). $h_d$ is the stress-test minimum in dimension $d$. Stall indicates failure at the final prescribed step. For the separate smooth test, $e_d$ is the final $L^2$ error and $T_d$ the median full run time in ms over three repeats after warm-up.",
    )


def surfaces():
    rows = []
    allruns = []
    for nx in [30, 60]:
        for profile in ["smooth", "spot"]:
            for ma in [0, 0.005, 0.05]:
                data = read(folder / f"surface_{nx}_{profile}_{ma:g}.csv")
                assert len(data) == 104 and np.isclose(data[-1]["t"], 1.55)
                assert all(
                    r["h_min"] > 0 and r["c_min"] > 0 and r["retries"] == 0
                    for r in data
                )
                allruns += data
                center = min(x["center"] for x in data if x["phase"] == "hold")
                if not ma:
                    reference = center
                row = [
                    str(nx),
                    profile,
                    f"{ma:g}",
                    f"{center:.6f}",
                    f"{100 * (center / reference - 1):.2f}",
                    f"{min(r['c_min'] for r in data):.4f}",
                    f"{1 - ma * max(r['c_max'] for r in data):.3f}",
                ]
                rows.append(row)
                print("surface", row)
    for key in ["film_error", "surface_error", "defect", "raw"]:
        print(key, max(abs(x[key]) for x in allruns))
    table(
        "tab7_surface",
        "Planar transport and central thickness in exploratory blink cycles.",
        [
            (
                [
                    "$N_x$",
                    "Profile",
                    r"$\mathrm{Ma}$",
                    r"$h_{\rm focus}$",
                    r"Change (\%)",
                    r"$c_{\min}$",
                    r"$\sigma_{\min}$",
                ],
                rows,
            )
        ],
        r"$N_y=2N_x/3$. Changes are signed relative to the matching passive run. Concentration and tension extrema span all accepted steps. Negative extrapolated tension limits the linear law to a numerical stress test.",
    )


if __name__ == "__main__":
    temporal()
    controls()
    surfaces()
