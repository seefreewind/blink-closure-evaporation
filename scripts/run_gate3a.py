"""Reproduce the shared-grid scaling audit and triangular ALE verification."""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(root / ".mpl"))
out = root / "results/gate3a"


def save(name, rows):
    with (out / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def col(rows, key):
    return np.array([r[key] for r in rows], dtype=float)


def stats(rows):
    return dict(
        steps=len(rows),
        seconds_per_step=col(rows, "seconds").mean(),
        raw=max((r["raw"] for r in rows if r["raw"] is not None), default=None),
        scaled=max(
            (r["scaled"] for r in rows if r["scaled"] is not None), default=None
        ),
        retries=int(sum(col(rows, "retries"))),
        max_newton=int(max(col(rows, "iterations"))),
        min_h=min(col(rows, "minimum")),
        end=rows[-1]["t"],
    )


def plots(plt, scaling, conv, runs, fields):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for k, label in [("raw", "Original system"), ("scaled", "Block transform + Ruiz")]:
        ax.semilogy(col(scaling, "t"), col(scaling, k), label=label)
    ax.set(
        xlabel="Blink time",
        ylabel="Estimated condition number (1-norm)",
        title="Refined 1D blink",
    )
    ax.legend()
    for dt, style in [(5e-5, "o-"), (2.5e-5, "x--")]:
        r = [v for v in conv if v["dt"] == dt]
        n = col(r, "N")
        bx.loglog(n, col(r, "L2"), style, label=f"Δt = {dt:g}")
    bx.loglog(n, 0.012 * (8 / n) ** 2, ":", color="black", label="Order 2")
    bx.set(
        xlabel="Subdivisions per axis",
        ylabel="L² error",
        title="Moving 2D domain",
        xticks=n,
        xticklabels=[str(int(v)) for v in n],
    )
    bx.minorticks_off()
    bx.legend()
    fig.savefig(out / "scaling_mms.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for ax, name in zip(axes[:2], ["protected", "baseline"], strict=True):
        u, x = fields[name]
        mid = len(u) // 2
        side = int(np.sqrt(len(u)))
        a = mid - side // 2
        ax.plot(x[a : a + side, 0], u[a : a + side], ".-", label=name)
        ax.axhline(0, color="gray", ls=":")
        ax.set(
            xlabel="x at mid-height",
            ylabel="Thickness",
            title=f"{name.capitalize()} at t = {runs[name][-1]['t']:g}",
            ylim=(-0.01, 0.21),
        )
        axes[2].plot(col(runs[name], "t"), col(runs[name], "minimum"), ".-", label=name)
    axes[2].set(xlabel="Time", ylabel="Minimum thickness", title="Focal evaporation")
    axes[2].axhline(0, color="gray", ls=":")
    axes[2].legend()
    fig.savefig(out / "focal.png", dpi=160)
    plt.close(fig)


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scipy

    from thinfilm_ale.blink1d import Blink, cycle
    from thinfilm_ale.gate3a import energy_case, focal, free_stream, mms
    from thinfilm_ale.scaling import replay

    out.mkdir(parents=True, exist_ok=True)
    r = replay()
    save("scaling", r)
    ref = min(x["reference"] for x in r if x["reference"] is not None)
    line = min(x["line"] for x in r if x["line"] is not None)
    raw = max(col(r, "raw"))
    scaled = max(col(r, "scaled"))
    adaptive, _ = cycle(Blink(n=64))
    save("adaptive_1d", adaptive)
    independent = min(x["line"] for x in adaptive if x["line"] is not None)
    a = dict(
        raw=raw,
        scaled=scaled,
        ratio=raw / scaled,
        reference=ref,
        line=line,
        absolute_error=abs(line - ref),
        comparison="Gate 2 refined accepted times, rejected trial matrices included in condition maxima",
        adaptive_steps=len(adaptive) - 1,
        adaptive_line=independent,
        adaptive_difference=abs(independent - ref),
        adaptive_matches=bool(abs(independent - ref) <= 1e-10),
    )
    a["pass"] = bool(
        raw / scaled >= 100 and scaled <= 3.1e8 and abs(line - ref) <= 1e-10
    )
    g = free_stream()
    save("gcl", g)
    b = dict(**stats(g), error=max(col(g, "error")), residual=max(col(g, "gcl")))
    b["pass"] = bool(max(b["error"], b["residual"]) < 1e-13)
    conv = []
    for dt in [5e-5, 2.5e-5]:
        prev = None
        for n in [8, 16, 32, 64]:
            rows, e = mms(n, dt)
            save(f"mms_{n}_{dt:g}", rows)
            conv.append(
                dict(
                    N=n,
                    dt=dt,
                    L2=e,
                    order=np.log2(prev / e) if prev is not None else None,
                    **stats(rows),
                )
            )
            prev = e
    save("convergence", conv)
    c = dict(
        runs=conv, min_order=min(x["order"] for x in conv if x["order"] is not None)
    )
    c["pass"] = bool(c["min_order"] >= 1.90)
    e = energy_case()
    save("energy", e)
    d = dict(
        energy=stats(e), max_dE=max(col(e, "dE")), identity=max(abs(col(e, "defect")))
    )
    runs = {}
    fields = {}
    for name in ["protected", "baseline"]:
        rows, u, x = focal(name == "baseline")
        runs[name] = rows
        fields[name] = (u, x)
        save(name, rows)
        d[name] = stats(rows)
    # Any exhausted step raises before this point.
    d["protected"]["unrecovered"] = 0
    d["pass"] = bool(
        d["max_dE"] <= 1e-12
        and d["identity"] < 1e-12
        and d["protected"]["min_h"] > 0
        and d["protected"]["end"] == 1.6e-6
        and d["baseline"]["min_h"] < 0
    )
    plots(plt, r, conv, runs, fields)
    data = dict(
        Gate3A_0=a,
        Gate3A_1=b,
        Gate3A_2=c,
        Gate3A_3=d,
        numerical_pass=all(x["pass"] for x in (a, b, c, d)),
        timing="Geometry, assembly, Newton, raw and scaled LU with Hager estimates, including retries. Excludes output and postprocessing.",
        versions=dict(
            python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__
        ),
    )
    (out / "gate3a_summary.json").write_text(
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
    print("Numerical gates (matched time grid):", data["numerical_pass"])
    return int(not data["numerical_pass"])


if __name__ == "__main__":
    sys.exit(main())
