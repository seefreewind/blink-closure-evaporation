"""Run the numerical gates. Run ruff check . and pytest -q separately."""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl"))

os.environ["MPLBACKEND"] = "Agg"
out = ROOT / "results/gate1"


def save(name, rows):
    with (out / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def col(rows, k):
    return np.array([r[k] for r in rows])


def main():
    import matplotlib
    import matplotlib.pyplot as plt
    import scipy

    from thinfilm_ale.benchmarks import free_stream, mms, stress

    out.mkdir(exist_ok=True, parents=True)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    ax, bx, cx, dx = axes.flat
    rows = free_stream()
    save("gcl", rows)
    a = {k: float(max(col(rows, k))) for k in ("error", "balance", "drift", "gcl")}
    a.update(final_drift=rows[-1]["drift"], steps=len(rows), threshold=1e-13)
    a["pass"] = max(a["error"], a["balance"]) < a["threshold"]
    for key in ("mass", "L"):
        ax.plot(col(rows, "t"), col(rows, key), "--" if key == "L" else "-", label=key)
    ax.set(xlabel="Time", ylabel="Mass or length", title="Free stream")
    ns = [32, 64, 128, 256]
    runs = []
    for dt in (5e-5, 2.5e-5):
        r = [mms(n, dt) for n in ns]
        for i, x in enumerate(r):
            x["order"] = np.log2(r[i - 1]["L2"] / x["L2"]) if i else None
        runs.extend(r)
        bx.loglog(ns, col(r, "L2"), "o-" if dt == 5e-5 else "x--", label=f"dt = {dt:g}")
    save("mms", runs)
    bx.set(xlabel="Elements", ylabel="L² error", title="Moving-domain MMS")
    b = dict(
        runs=runs,
        threshold=1.9,
        min_order=min(x["order"] for x in runs if x["order"] is not None),
    )
    b["pass"] = bool(b["min_order"] >= 1.9)
    c = dict(energy_tolerance=1e-12)
    for name, base, fixed, sign in [
        ("protected", False, False, -1),
        ("baseline", True, False, -1),
        ("dissipative", False, True, -1),
        ("original", False, True, 1),
    ]:
        r = stress(base, fixed, sign)
        save(name, r)
        y = col(r, "energy" if fixed else "minimum")
        (dx if fixed else cx).plot(col(r, "t"), y - y[0] if fixed else y, label=name)
        c[name] = dict(
            steps=len(r) - 1,
            end=r[-1]["t"],
            min_h=min(col(r, "minimum")),
            failures=int(sum(col(r, "retries"))),
            max_iterations=int(max(col(r, "iterations"))),
            mass_change=r[-1]["mass"] - r[0]["mass"],
        )
        if fixed:
            c[name].update(max_dE=max(np.diff(y)), total_dE=y[-1] - y[0])
    u = c["protected"]
    c["pass"] = bool(
        u["min_h"] > 0
        and u["end"] == 1.6e-6
        and u["failures"] == 0
        and c["dissipative"]["max_dE"] <= 1e-12
        and c["baseline"]["min_h"] < 0
    )
    cx.axhline(0, color="gray", lw=0.7)
    cx.set(xlabel="Time", ylabel="Minimum thickness", title="Localized evaporation")
    dx.set(xlabel="Time", ylabel="Energy change", title="Fixed domain")
    for axis in axes.flat:
        axis.legend()
        axis.grid(alpha=0.2)
    fig.savefig(out / "diagnostics.png", dpi=180)
    plt.close(fig)
    result = dict(
        Gate1A=a,
        Gate1B=b,
        Gate1C=c,
        numerical_pass=all(x["pass"] for x in (a, b, c)),
        versions=dict(
            python=sys.version.split()[0],
            numpy=np.__version__,
            scipy=scipy.__version__,
            matplotlib=matplotlib.__version__,
        ),
    )
    data = json.dumps(result, indent=2, allow_nan=False)
    (out / "gate1_summary.json").write_text(data + "\n")
    with (out / "manifest.sha256").open("w") as f:
        for path in sorted(out.rglob("*")):
            if (
                path.is_file()
                and path != out / "manifest.sha256"
                and not path.name.startswith("._")
            ):
                f.write(
                    f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(out)}\n"
                )
    print(data)
    return int(not result["numerical_pass"])


if __name__ == "__main__":
    sys.exit(main())
