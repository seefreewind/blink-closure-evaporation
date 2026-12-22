"""Run the closed-film numerical gates and archive all six sweep trajectories."""

import csv
import hashlib
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(root / ".mpl"))
out = root / "results/gate2"


def save(name, rows):
    with (out / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def col(r, key):
    return np.array([x[key] for x in r], dtype=float)


def summarize(b, r, z):
    m = col(r, "mass")
    L = col(r, "L")
    c = col(r, "cmass")
    lines = [x for x in r if x["line"] is not None]
    low = min(lines, key=lambda x: x["line"], default=None)
    loss = np.cumsum(b.E * col(r, "dt") * L)
    return dict(
        steps=len(r) - 1,
        min_L=L.min(),
        end=r[-1]["t"],
        mean_peak=max(m / L),
        mean_final=m[-1] / L[-1],
        drift=max(abs(m - m[0])) / m[0],
        mass_balance=max(abs(m + loss - m[0])) / m[0],
        c_drift=max(abs(c - c[0])) / c[0],
        min_h=z[:, 0].min(),
        min_c=z[:, 2].min(),
        first_precursor=next((x["t"] for x in r if x["minimum"] <= 0.05), None),
        first_nonpositive=next((x["t"] for x in r if x["minimum"] <= 0), None),
        line_min=low["line"] if low else None,
        line_time=low["t"] if low else None,
        line_x=low["x_line"] if low else None,
        center=low["interior"] if low else None,
        first_line=lines[0]["t"] if lines else None,
        visible=any(
            x["phase"] == "hold" and x["line"] < 0.8 * x["interior"] for x in lines
        ),
        min_dt=min(col(r[1:], "dt")),
        max_dt=max(col(r, "dt")),
        newton_min=int(min(col(r[1:], "iterations"))),
        newton_mean=col(r[1:], "iterations").mean(),
        newton_max=int(max(col(r, "iterations"))),
        halvings=int(sum(col(r, "retries"))),
        cond_min=min(col(r[1:], "kmin")),
        cond_max=max(col(r[1:], "kmax")),
        max_residual=max(col(r, "residual")),
        singular=0,
        unrecovered=0,
        pin_error=np.max(abs(z[:, 0, [0, -1]] - b.men)) if b.men else None,
    )


def plot(plt, r, z, a, closed, sweeps):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    ax, bx, cx, dx = axes.flat
    t = col(r, "t")
    s = np.linspace(0, 1, z.shape[-1])
    for time in [0, 0.15, 0.53, 0.88, 1.28]:
        i = np.argmin(abs(t - time))
        ax.semilogy(s * r[i]["L"], z[i, 0], label=f"t={t[i]:.3f}")
        bx.semilogy(s * r[i]["L"], z[i, 2], label=f"t={t[i]:.3f}")
    ax.set(xlabel="x", ylabel="Film thickness")
    bx.set(xlabel="x", ylabel="Surfactant concentration")
    for b, rows in sweeps:
        cx.plot(col(rows, "t"), col(rows, "line"), label=f"E={b.E:g}, Ma={b.Ma:g}")
    cx.set(
        xlabel="Time", ylabel="Black-line thickness", ylim=(0, 1.1), xlim=(0.45, t[-1])
    )
    cx.axhline(0.05, color="gray", ls=":")
    for key in ["minimum", "line", "interior"]:
        dx.semilogy(t, col(r, key), label=key)
    dx.set(xlabel="Time", ylabel="Thickness")
    for axis in axes.flat:
        axis.legend(fontsize=8)
    fig.savefig(out / "blink.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), layout="constrained")
    for axis, (rows, keys, title) in zip(
        axes.flat,
        [
            (r, ["dt"], "Accepted time step"),
            (r, ["iterations", "retries"], "Newton and rejected steps"),
            (r, ["mass", "cmass"], "Film and surfactant mass"),
            (r, ["energy"], "Blink film energy"),
            (closed, ["mass", "L"], "Closed film mass and length"),
            (a, ["energy"], "Fixed film energy"),
        ],
        strict=True,
    ):
        for key in keys:
            axis.plot(col(rows, "t"), col(rows, key), label=key)
        axis.set(xlabel="Time", ylabel=title)
        if len(keys) > 1:
            axis.legend()
    axes[1, 1].set_yscale("log")
    fig.savefig(out / "diagnostics.png", dpi=160)
    plt.close(fig)


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scipy

    from thinfilm_ale.blink1d import Blink, closed_case, cycle, energy_case

    out.mkdir(parents=True, exist_ok=True)
    a = energy_case()
    save("energy", a)
    A = dict(
        A=8.0,
        precursor=0.05,
        min_h=min(col(a, "minimum")),
        steps=len(a) - 1,
        initial=a[0]["energy"],
        final=a[-1]["energy"],
        max_dE=max(np.diff(col(a, "energy"))),
        identity_error=max(abs(col(a, "balance"))),
    )
    A["pass"] = bool(
        A["max_dE"] <= 1e-12 and A["min_h"] > 0 and A["identity_error"] < 1e-12
    )
    rejects = []

    def run(name, b):
        log = []
        r, z = cycle(b, rejections=log)
        rejects.extend(dict(case=name, **x) for x in log)
        save(name, r)
        v = summarize(b, r, z)
        v.update(case=name, E=b.E, Ma=b.Ma)
        return v, r, z

    B, closed, _ = run("closed", replace(closed_case(), scaled=False))
    B["pass"] = bool(
        B["drift"] < 1e-12
        and np.isclose(B["mean_peak"], 10)
        and np.isclose(B["mean_final"], 1)
    )
    base = Blink(scaled=False)
    sweep = []
    series = []

    def passed(v):
        return bool(
            v["min_h"] > 0
            and v["min_c"] >= 0
            and v["visible"]
            and v["c_drift"] < 1e-12
            and v["mass_balance"] < 1e-12
            and np.isfinite(v["cond_max"])
            and v["pin_error"] < 1e-12
            and np.isclose(v["end"], base.down + base.pause + base.up + base.hold)
        )

    for i in range(3):
        for j in range(2):
            b = replace(base, E=i * base.E, Ma=j * base.Ma)
            v, r, z = run(f"blink_E{i}_Ma{j}", b)
            v["pass"] = passed(v)
            sweep.append(v)
            series.append((b, r))
            if i == j == 1:
                C, main_rows, profiles = v, r, z
    fine, _, _ = run("refined", replace(base, n=64))
    fine["pass"] = passed(fine)
    save("sweep", sweep)
    if rejects:
        save("rejections", rejects)
    np.savez_compressed(
        out / "fields.npz",
        t=col(main_rows, "t"),
        L=col(main_rows, "L"),
        h=profiles[:, 0],
        p=profiles[:, 1],
        c=profiles[:, 2],
    )
    plot(plt, main_rows, profiles, a, closed, series)
    result = dict(
        Gate2A=A,
        Gate2B=B,
        Gate2C=C,
        sweep=sweep,
        refined=fine,
        closed_params=asdict(closed_case()),
        blink_params=asdict(base),
        precursor=0.05,
        line_definition="Strict interior minimum in outer quarter below central-quarter mean. Visible if at least 20% thinner during hold.",
        flux="Q-wh=0 and (u_s-w)c-c_x/Pe=0 at endpoints. Constant evaporation throughout cycle.",
        condition="Hager 1-norm lower estimate, unscaled coupled Jacobians including rejected attempts",
        numerical_pass=all(v["pass"] for v in [A, B, C, *sweep, fine]),
        versions=dict(
            python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__
        ),
    )
    (out / "gate2_summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    with (out / "manifest.sha256").open("w") as f:
        for p in sorted(out.iterdir()):
            if (
                p.is_file()
                and p.name != "manifest.sha256"
                and not p.name.startswith("._")
            ):
                f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n")
    print("Numerical pass:", result["numerical_pass"])
    return int(not result["numerical_pass"])


if __name__ == "__main__":
    sys.exit(main())
