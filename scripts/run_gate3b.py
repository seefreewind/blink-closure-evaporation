"""Run the curved-eye mass, blink and two-grid production benchmarks."""

import csv
import hashlib
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(root / ".mpl"))
out = root / "results/gate3b"


def save(name, rows):
    with (out / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plots(plt, logs, snapshots):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    keys = [
        ("uniform", "closure", "Closure"),
        ("uniform", "opening_mid", "Opening"),
        ("uniform", "hold", "Uniform evaporation"),
        ("fine", "hold", "Focal thinning"),
    ]
    for ax, (name, phase, label) in zip(axes.flat, keys, strict=True):
        x, h, tri, t = snapshots[name][phase]
        vmax = max(h) if phase != "hold" else 2.0
        im = ax.tricontourf(
            *x.T, tri, h, levels=np.linspace(0, vmax, 41), cmap="viridis", extend="max"
        )
        if phase == "hold":
            ax.tricontour(
                *x.T,
                tri,
                h,
                levels=[0.1, 0.6, 0.85, 1.0],
                colors="white",
                linewidths=0.6,
            )
        ax.set(title=f"{label}   t = {t:.3f}", xlabel="x", ylabel="y")
        fig.colorbar(im, ax=ax, label="h", ticks=np.linspace(0, vmax, 5))
    fig.savefig(out / "snapshots.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for name, label in [("focal", "24 × 16"), ("fine", "48 × 32")]:
        rows = logs[name]
        for ax, (key, ylabel) in zip(
            axes.flat,
            [
                ("area", "Smallest triangle area"),
                ("kmin", "Minimum interior stiffness weight"),
                ("negative_fraction", "Negative edge fraction"),
                ("relative_balance", "Relative mass balance error"),
            ],
            strict=True,
        ):
            ax.plot([x["t"] for x in rows], [x[key] for x in rows], label=label)
            ax.set(xlabel="Time", ylabel=ylabel)
            ax.legend()
    fig.savefig(out / "mesh_quality.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for name, label in [
        ("uniform", "Uniform"),
        ("focal", "Focal 24 × 16"),
        ("fine", "Focal 48 × 32"),
    ]:
        hold = [x for x in logs[name] if x["phase"] == "hold"]
        for ax, key in zip(axes, ["center", "upper"], strict=True):
            ax.plot([x["t"] for x in hold], [x[key] for x in hold], ".-", label=label)
    axes[0].axhline(0.05, ls=":", color="gray", label="Precursor")
    for ax, title in zip(axes, ["Central thickness", "Upper black line"], strict=True):
        ax.set(xlabel="Interblink time (cycle clock)", ylabel="h", title=title)
        ax.legend()
    fig.savefig(out / "thinning.png", dpi=160)
    plt.close(fig)


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scipy

    from thinfilm_ale.blink2d import cycle, metrics
    from thinfilm_ale.palpebral2d import cases

    out.mkdir(parents=True, exist_ok=True)
    runs = cases()
    logs = {}
    snaps = {}
    audit = {}
    for name, b in runs.items():
        rows, s = cycle(b, compute_cond=False)
        logs[name] = rows
        snaps[name] = s
        save(name, rows)
        v = metrics(rows)
        v["parameters"] = asdict(b)
        complete = np.isclose(
            v["end"], b.down + b.pause + b.up + b.hold
        ) and np.isclose(v["min_aperture"], b.gap)
        common = (
            complete
            and v["area_min"] > 0
            and v["min_h"] > 0
            and v["max_pin_error"] < 1e-12
            and v["all_k_min"] >= 0
            and not v["unrecovered"]
            and not v["singular"]
        )
        if name == "closed":
            ok = v["max_relative_balance"] < 1e-12 and v["evaporated"] == 0
        else:
            ok = v["max_balance"] < 1e-11 and v["visible"] and v["evaporated"] > 0
            if b.spot:
                ok = ok and v["center_is_min"] and v["focal"] < 0.1
        v["pass"] = bool(common and ok)
        audit[name] = v
    coarse, fine = audit["focal"], audit["fine"]
    compare = {}
    for key in ("focal", "black_line", "seconds_per_step", "halvings"):
        a, b = coarse[key], fine[key]
        compare[key] = dict(
            coarse=a,
            fine=b,
            absolute_difference=abs(a - b),
            relative_to_fine=abs(a - b) / b if b else None,
        )
    compare["same_precursor_classification"] = (
        coarse["first_center_le_precursor"] is None
    ) == (fine["first_center_le_precursor"] is None)
    flags = dict(
        Gate3B_1=audit["closed"]["pass"],
        Gate3B_2=audit["uniform"]["pass"] and coarse["pass"],
        Gate3B_3=coarse["pass"] and fine["pass"],
    )
    plots(plt, logs, snaps)
    data = dict(
        gates=flags,
        numerical_pass=all(flags.values()),
        runs=audit,
        comparison=compare,
        precursor=0.05,
        compute_cond=False,
        notes=[
            "All quantities are dimensionless. Evaporation only during hold. No flux relative to the entire boundary.",
            "Production timers include geometry, assembly, Ruiz, sparse LU, Newton and retries. Condition estimates at four phase ends are outside timers.",
            "Black line uses strict vertical minima in the outer quarter on each lid over the central half-width. Track the larger of the two side minima, minimized over opening and hold.",
            "Visibility requires simultaneous troughs across at least half the sampled columns and both side minima below 80% of center thickness during hold.",
            "Near-precursor focal test requires a positive central minimum below 0.10. Crossing 0.05 is reported separately.",
            "Gate 3B-3 requires both runs and a quantitative comparison. No convergence tolerance was specified.",
        ],
        versions=dict(
            python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__
        ),
    )
    (out / "gate3b_summary.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    with (out / "manifest.sha256").open("w") as f:
        for p in sorted(out.iterdir()):
            if (
                p.is_file()
                and p.name != "manifest.sha256"
                and not p.name.startswith("._")
            ):
                f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n")
    print(flags)
    return int(not data["numerical_pass"])


if __name__ == "__main__":
    sys.exit(main())
