"""Rebuild vector figures and booktabs fragments solely from audited gate outputs."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from run_gate3c import manifest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results"
PAPER = ROOT / "paper"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl"))
os.environ["MPLBACKEND"] = "Agg"


def read(file):
    with (DATA / file).open() as f:
        return list(csv.DictReader(f))


def col(rows, k):
    return np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in rows])


def load():
    data = []
    for g in ["gate1", "gate2", "gate3a", "gate3b", "gate3c"]:
        d = DATA / g
        for entry in (d / "manifest.sha256").read_text().splitlines():
            digest, name = entry.split("  ")
            if hashlib.sha256((d / name).read_bytes()).hexdigest() != digest:
                raise ValueError(name)
        data.append(json.loads((d / (g + "_summary.json")).read_text()))
    return data


blue, orange, green, pink = "#0072B2", "#C44700", "#008568", "#AE4986"
colors = [blue, orange, green]
ink = "#192D40"


def panel(ax, tag, title):
    ax.set_title(
        r"$\mathbf{(" + tag + r")}$  " + title,
        loc="left",
        pad=9,
        fontsize=10.5,
        color=ink,
    )
    ax.grid(axis="y", color="#dbe2e7", lw=0.55)
    ax.set_axisbelow(True)


def export(fig, name):
    from matplotlib import pyplot as plt

    for ext in (".pdf", ".png"):
        fig.savefig(
            PAPER / "figures" / (name + ext),
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.06,
        )
    plt.close(fig)


def pair(plt, h=3.05):
    return plt.subplots(1, 2, figsize=(7.35, h), layout="constrained")


def verification(plt, mms):
    fig, (a, b) = pair(plt)
    panel(a, "a", "Moving-domain convergence")
    panel(b, "b", "Geometric and mass residuals")
    for i, r in enumerate(mms):
        a.loglog(
            col(r, "N"),
            col(r, "L2"),
            marker=["o", "s"][i],
            color=colors[i],
            label=f"{i + 1}D",
            ms=5,
            mfc="white",
        )
    a.set(xlabel="Subdivisions per axis, $N$", ylabel=r"$L^2$ error in $h$")
    xt = sorted(set(np.concatenate([col(r, "N") for r in mms]).astype(int)))
    a.set_xticks(xt, labels=xt)
    a.minorticks_off()
    a.plot([64, 128, 128, 64], [0.004, 0.004, 0.001, 0.004], color=ink, lw=1)
    a.text(137, 0.00165, "2")
    a.text(86, 0.005, "1")
    a.legend(loc="lower left")
    for i, (file, k, label) in enumerate(
        [
            ("gate1/gcl", "gcl", "1D GCL"),
            ("gate3a/gcl", "gcl", "2D GCL"),
            ("gate2/closed", "mass", "1D mass"),
            ("gate3b/closed", "relative_balance", "2D mass"),
        ]
    ):
        r = read(file + ".csv")
        y = col(r, k)
        if k == "mass":
            y = abs(y - y[0]) / y[0]
        t = col(r, "t")
        b.scatter(
            t / t[-1],
            y * 1e16,
            s=10,
            marker=["o", "x", "+", "s"][i],
            lw=0.8,
            color=[blue, orange, green, pink][i],
            label=label,
            alpha=0.85,
        )
    b.set(
        xlabel="Fraction of cycle",
        ylabel=r"Residual ($10^{-16}$)",
        ylim=(-0.3, 6.4),
    )
    b.legend(ncol=2, loc="upper center", columnspacing=0.9, handletextpad=0.2)
    export(fig, "fig1_gcl_mms")


def stress(plt, one, two):
    fig = plt.figure(figsize=(7.35, 3.45), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1])
    a, b, c = (
        fig.add_subplot(gs[:, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, 1]),
    )
    panel(a, "a", "Strong evaporation")
    panel(b, "b", "Non-convex potential")
    for i, g in enumerate(["gate1", "gate3a"]):
        for j, kind in enumerate(["protected", "baseline"]):
            r = read(f"{g}/{kind}.csv")
            t = col(r, "t") * 1e6
            y = col(r, "minimum")
            assert min(y) == [one, two][i][kind]["min_h"]
            a.plot(
                t,
                y,
                ["-", "--"][j],
                color=colors[i],
                marker=["o", "s"][i],
                ms=3.5,
                markevery=2,
                mfc="white",
                label=f"{i + 1}D " + ["lumped", "baseline"][j],
            )
            a.scatter(t[y < 0], y[y < 0], s=40, color="#9a2040", marker="x", zorder=5)
    a.axhline(0, lw=0.8, c=ink)
    a.axhspan(-0.007, 0, color="#fce7e7")
    a.set(xlabel=r"Time ($10^{-6}$)", ylabel="Minimum thickness", ylim=(-0.007, 0.068))
    a.legend(ncol=2, columnspacing=0.7, loc="upper center", handlelength=1.6)
    for i, (g, k) in enumerate([("gate2", "balance"), ("gate3a", "defect")]):
        r = read(g + "/energy.csv")
        x = col(r, "t")
        x /= x[-1]
        b.plot(x, col(r, "energy"), color=colors[i], label=f"{i + 1}D")
        c.plot(x, col(r, k) * 1e14, color=colors[i], lw=1, marker=".", ms=3)
    b.set_ylabel(r"Energy $E^n$")
    b.legend()
    c.axhline(0, color=ink, lw=0.45)
    c.set(xlabel="Fraction of run", ylabel=r"Defect ($10^{-14}$)")
    export(fig, "fig2_positivity_energy")


def blink(plt, sweep, scale):
    fig = plt.figure(figsize=(7.35, 5.3), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    a, b, c = (
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, :]),
    )
    panel(a, "a", "Film profiles")
    panel(b, "b", "Black-line thinning")
    panel(c, "c", "Refined 1D blink")
    z = np.load(DATA / "gate2/fields.npz")
    r = read("gate2/blink_E1_Ma1.csv")
    np.testing.assert_array_equal(z["t"], col(r, "t"))
    for i, (phase, label) in enumerate(
        [("closure", "Closed"), ("opening", "Reopened"), ("hold", "End of hold")]
    ):
        j = max(k for k, x in enumerate(r) if x["phase"] == phase)
        h = z["h"][j]
        a.semilogy(
            np.linspace(0, 1, len(h)),
            h,
            color=colors[i],
            ls=["-", "--", "-"][i],
            label=label,
        )
    a.set(xlabel=r"$x/L(t)$", ylabel="Thickness", ylim=(0.08, 60))
    a.legend(loc="lower left")
    for j, v in enumerate(sweep):
        r = read("gate2/" + v["case"] + ".csv")
        y = col(r, "line")
        assert np.nanmin(y) == v["line_min"]
        t = col(r, "t")
        mask = np.array([x["phase"] == "hold" for x in r])
        b.plot(
            t[mask],
            y[mask],
            color=colors[j // 2],
            ls="-" if v["Ma"] else "--",
            label=f"{v['E']:g}, {v['Ma']:g}",
        )
    b.set(xlabel="Cycle time", ylabel="Black-line thickness", ylim=(0.055, 0.3))
    b.legend(
        title=r"$E,\ \mathrm{Ma}$",
        ncol=2,
        loc="upper right",
        columnspacing=0.7,
        handlelength=1.4,
    )
    r = read("gate3a/scaling.csv")
    for k, label, color in [
        ("raw", "Original", orange),
        ("scaled", "Block transform + Ruiz", blue),
    ]:
        assert max(col(r, k)) == scale[k]
        c.semilogy(col(r, "t"), col(r, k), c=color, label=label)
    c.set(xlabel="Cycle time", ylabel=r"Estimated $\kappa_1$")
    c.legend(loc="upper right")
    export(fig, "fig3_1d_blink_marangoni")


def contours(plt, data):
    z = np.load(DATA / "gate3c/fields96.npz")
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 4.85), layout="constrained")
    for ax, k, tag, title in zip(
        axes.flat,
        ["closure", "opening", "uniform", "hold"],
        "abcd",
        [
            "Closure (10× vertical)",
            "Reopened eye",
            "Uniform evaporation",
            "Focal evaporation",
        ],
        strict=True,
    ):
        xy, h = z[k + "_xy"], z[k + "_h"]
        v = data["fields"][k]
        assert min(h) == v["minimum"] and max(h) == v["maximum"]
        panel(ax, tag, title)
        ax.grid(False)
        cap = np.ceil(max(h))
        if k == "closure":
            cap = np.ceil(cap / 5) * 5
        cs = ax.tricontourf(
            *xy.T, z["tri"], h, levels=np.linspace(0, cap, 51), cmap="viridis"
        )
        cs.set_edgecolor("face")
        cs.set_linewidth(0.05)
        cb = fig.colorbar(
            cs, ax=ax, shrink=0.95, pad=0.025, ticks=np.linspace(0, cap, 5)
        )
        cb.solids.set_rasterized(False)
        cb.ax.set_title("$h$", fontsize=10)
        ax.set(xlabel="$x$", ylabel="$y$", xticks=[-8, -4, 0, 4, 8])
        if k in ("hold", "uniform"):
            ax.tricontour(
                *xy.T,
                z["tri"],
                h,
                levels=[0.2] if k == "hold" else [0.9],
                colors="white",
                linewidths=0.8,
            )
        ax.text(
            0.02,
            0.98,
            f"$t={v['t']:.2f}$",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
        )
    export(fig, "fig4_2d_palpebral_blink")


def meshplot(plt, data):
    """Compare recorded trajectories and measured sparse-direct solve costs."""
    fig = plt.figure(figsize=(7.45, 5.35), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[0.16, 1, 1])
    top = fig.add_subplot(gs[0, :])
    top.axis("off")
    a, b, c, d = [
        fig.add_subplot(gs[i, j]) for i, j in [(1, 0), (2, 0), (1, 1), (2, 1)]
    ]
    panel(a, "a", "Central thinning")
    panel(c, "b", "Mesh quality")
    levels = data["levels"]
    palette = [blue, orange, green, pink]
    styles = ["-", "--", "-.", (0, (1.3, 1.2))]
    for i, v in enumerate(levels):
        name = {24: "gate3b/focal", 48: "gate3b/fine"}.get(
            v["nx"], f"gate3c/fine{v['nx']}"
        )
        rows = read(name + ".csv")
        t = col(rows, "t")
        mask = np.array([q["phase"] == "hold" for q in rows])
        style = dict(color=palette[i], ls=styles[i], lw=1.55)
        h = col(rows, "center")[mask]
        line = np.maximum(col(rows, "upper"), col(rows, "lower"))[mask]
        assert min(h) == v["focal"] and np.nanmin(line) == v["black_line"]
        assert min(col(rows, "area")) == v["area_min"]
        a.semilogy(t[mask], h, label=f"{v['nx']} × {v['ny']}", **style)
        a.plot(t[-1], h[-1], "o", color=palette[i], ms=3)
        b.plot(t[mask], line, **style)
        c.semilogy(t, col(rows, "area"), **style)
    top.legend(
        *a.get_legend_handles_labels(),
        ncol=len(levels),
        loc="center",
        fontsize=9,
        handlelength=3,
    )
    a.axhline(data["precursor"], color=ink, ls=":", lw=0.9)
    a.text(0.025, data["precursor"] * 1.10, r"$h_*$", transform=a.get_yaxis_transform())
    a.set_ylabel("Central $h$")
    b.set(xlabel="Cycle time", ylabel="Black-line $h$")
    c.set(xlabel="Cycle time", ylabel=r"$\min_K |K|$")
    c.text(
        0.98,
        0.04,
        f"{min(v['nonnegative_pct'] for v in levels):g}% non-negative edges",
        transform=c.transAxes,
        ha="right",
        fontsize=8,
    )
    # The mixed system keeps one thickness and one pressure unknown per node.
    n = 2 * col(levels, "nodes")
    y = col(levels, "seconds_per_step") * 1000
    d.loglog(
        n,
        y[0] * (n / n[0]) ** 1.5,
        ":",
        c=ink,
        label=r"$O(\mathrm{DOF}^{1.5})$ reference",
    )
    d.loglog(n, y, "o-", mfc="white", c=blue, label="Measured")
    d.set_xticks(n, labels=[f"{int(x):,}" for x in n])
    d.minorticks_off()
    d.set(xlabel="Mixed-system DOF", ylabel="Time per step (ms)")
    d.legend(loc="upper left")
    export(fig, "fig5_2d_mesh_quality_convergence")


def main():
    import matplotlib.pyplot as plt

    for sub in ["figures", "tables"]:
        (PAPER / sub).mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.edgecolor": ink,
            "lines.linewidth": 1.6,
            "figure.constrained_layout.wspace": 0.055,
            "figure.constrained_layout.hspace": 0.055,
        }
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mesh-only", action="store_true", help="Refresh only Figure 5 and Table 4"
    )
    args = parser.parse_args()
    data = load()
    one, two, three, four, five = data
    if args.mesh_only:
        meshplot(plt, five)
        mesh_table(five)
        manifest(PAPER)
        return
    mms = [
        [r for r in g if r["dt"] == max(x["dt"] for x in g)]
        for g in (one["Gate1B"]["runs"], three["Gate3A_2"]["runs"])
    ]
    verification(plt, mms)
    stress(plt, one["Gate1C"], three["Gate3A_3"])
    blink(plt, two["sweep"], three["Gate3A_0"])
    contours(plt, five)
    meshplot(plt, five)
    tables(data, mms)
    manifest(PAPER)


def sci(x):
    m, e = f"{x:.5e}".split("e")
    return "$" + m + r"\times 10^{" + str(int(e)) + "}$"


def fmt(x, d=6):
    return "--" if x is None else f"{x:.{d}f}"


def percent(x):
    return "--" if x is None else fmt(x * 100, 2)


def table(name, caption, blocks, note):
    lines = [
        r"\begin{table*}[tbp]",
        r"\centering\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\caption{" + caption + "}",
        r"\label{tab:" + name + "}",
    ]
    for head, rows in blocks:
        lines += [
            r"\begin{tabular}{@{}l" + "r" * (len(head) - 1) + r"@{}}",
            r"\toprule",
            " & ".join(head) + r" \\",
            r"\midrule",
        ]
        for row in rows:
            assert len(head) == len(row)
            lines.append(" & ".join(map(str, row)) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}\par\smallskip"]
    lines += [
        r"\begin{minipage}{0.96\linewidth}\footnotesize " + note + r"\end{minipage}",
        r"\end{table*}",
    ]
    (PAPER / "tables" / (name + ".tex")).write_text("\n".join(lines) + "\n")


def tables(data, mms):
    one, two, three, four, five = data
    cases = [one["Gate1C"], three["Gate3A_3"]]
    rows = []
    for i, runs in enumerate(mms):
        for r in runs:
            rows.append(
                [
                    f"{i + 1}D",
                    r["N"],
                    sci(r["dt"]),
                    sci(r["end" if i else "t"]),
                    sci(r["L2"]),
                    fmt(r["order"], 4),
                ]
            )
    errors = [
        [key, sci(g), sci(m)]
        for key, g, m in [
            ("1D", one["Gate1A"]["gcl"], two["Gate2B"]["drift"]),
            (
                "2D",
                three["Gate3A_1"]["residual"],
                four["runs"]["closed"]["max_relative_balance"],
            ),
        ]
    ]
    table(
        "tab1_gcl_mms",
        "Moving-domain spatial convergence and conservation checks.",
        [
            (
                [
                    "Domain",
                    "$N$",
                    r"$\Delta t$",
                    "$T$",
                    r"$\|h_h-h_{\rm ex}\|_{L^2}$",
                    "Order",
                ],
                rows,
            ),
            (["Domain", "Maximum GCL residual", "Maximum relative mass drift"], errors),
        ],
        r"$N$ counts subdivisions per axis. The free-stream test measures the geometric conservation law (GCL) residual. Mass drift is measured separately on the closed moving domain.",
    )
    tests = []
    for i, v in enumerate(cases):
        de, identity = (
            (two["Gate2A"]["max_dE"], two["Gate2A"]["identity_error"])
            if not i
            else (v["max_dE"], v["identity"])
        )
        tests.append(
            [
                f"{i + 1}D",
                fmt(v["protected"]["min_h"], 8),
                fmt(v["baseline"]["min_h"], 8),
                sci(de),
                sci(identity),
            ]
        )
    table(
        "tab2_positivity_energy",
        "Minimum thickness under strong evaporation and fixed-domain energy checks.",
        [
            (
                [
                    "Domain",
                    r"Lumped $h_{\min}$",
                    r"Baseline $h_{\min}$",
                    r"$\max_n\Delta E^n$",
                    r"$\max_n |R_E^n|$",
                ],
                tests,
            )
        ],
        r"The baseline uses a consistent mass matrix and arithmetic mobility. The last two columns report a separate zero-evaporation test with a non-convex potential. $R_E^n$ denotes the energy identity defect.",
    )
    sweep = [
        [
            fmt(r["E"], 2),
            fmt(r["Ma"], 1),
            fmt(r["line_min"], 8),
            fmt(r["line_time"], 3),
            fmt(r["min_c"], 8),
            r["halvings"],
        ]
        for r in two["sweep"]
    ]
    table(
        "tab3_1d_sweep",
        "Evaporation and Marangoni effects during one blink.",
        [
            (
                [
                    "$E$",
                    r"$\mathrm{Ma}$",
                    r"$h_{\rm line,min}$",
                    r"$t_{\rm line,min}$",
                    r"$c_{\min}$",
                    "Halvings",
                ],
                sweep,
            )
        ],
        r"$E$ is the evaporation rate and $\mathrm{Ma}$ the Marangoni number. The time corresponds to the lowest detected black-line thickness. Halvings count rejected time steps.",
    )
    mesh_table(five)


def mesh_table(five):
    geometry = []
    values = []
    for v in five["levels"]:
        grid = "$" + str(v["nx"]) + r"\times " + str(v["ny"]) + "$"
        geometry.append(
            [
                grid,
                v["nodes"],
                v["triangles"],
                sci(v["area_min"]),
                sci(v["all_k_min"]),
                fmt(v["nonnegative_pct"], 1),
            ]
        )
        values.append(
            [
                grid,
                fmt(v["black_line"], 8),
                percent(v["black_line_change"]),
                fmt(v["focal"], 8),
                percent(v["focal_change"]),
                fmt(1000 * v["seconds_per_step"], 3),
                fmt(v["factor"], 2),
            ]
        )
    table(
        "tab4_2d_mesh_perf",
        "Mesh quality, minimum thickness and cost of the focal evaporation test.",
        [
            (
                [
                    "Grid",
                    "Nodes",
                    "Triangles",
                    r"$\min_K |K|$",
                    r"$\min k_{ij}$",
                    r"$k_{ij}\geq 0$ (\%)",
                ],
                geometry,
            ),
            (
                [
                    "Grid",
                    r"$h_{\rm line}$",
                    r"Change (\%)",
                    r"$h_{\rm focus}$",
                    r"Change (\%)",
                    "ms/step",
                    "Ratio",
                ],
                values,
            ),
        ],
        r"Changes are absolute differences divided by the finer value. Ratios compare mean times per step on consecutive meshes, excluding condition estimates. The final focal change "
        + ("meets" if five["below_10_percent"] else "exceeds")
        + r" the 10\% target.",
    )


if __name__ == "__main__":
    main()
