"""Rebuild the six figures and four tables used by main_revised.tex."""

import sys
from pathlib import Path

import build_paper_assets as base
import matplotlib.pyplot as plt
import numpy as np
from build_paper_assets import (
    DATA,
    blue,
    col,
    colors,
    fmt,
    green,
    ink,
    orange,
    panel,
    percent,
    pink,
    read,
)
from matplotlib.lines import Line2D
from run_gate3c import manifest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from thinfilm_ale.palpebral2d import Eye  # noqa: E402

PAPER = base.PAPER / "revised"
palette = [blue, orange, green, pink]
styles = ["-", "--", "-.", ":"]


def save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(
            PAPER / "figures" / f"{name}.{ext}",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.06,
        )
    plt.close(fig)


def geometry():
    fig, axs = plt.subplots(2, 2, figsize=(7.3, 5.1), layout="constrained")
    a, b, c, d = axs.flat
    for ax, key, title in zip(
        axs.flat,
        "abcd",
        [
            "Lid trajectory",
            "Fitted triangulation",
            "Sweep of a dual face",
            "Transport at a moving lid",
        ],
        strict=True,
    ):
        panel(ax, key, title)
        ax.axis("off")
    eye = Eye()
    grid = eye.grid()
    t = np.linspace(0, 1.55, 500)
    a.set_axis_on()
    a.plot(t, eye.aperture(t), c=blue)
    a.set(
        xlabel="Cycle time",
        ylabel="Relative aperture",
        ylim=(0, 1.16),
        xticks=[0, 0.3, 0.6, 0.9, 1.2, 1.5],
    )
    for x, y, lab, dx, dy in [
        (0, 1, "Open", 6, -7),
        (0.12, 0.1, "90% closure", 42, -4),
        (1.35, 1, "Reopened", -37, -22),
    ]:
        a.scatter(x, y, s=20, color=orange, zorder=4)
        a.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=9)
    for time, shift, tone in [(0, 1.75, blue), (0.12, -4.9, orange)]:
        xy = eye.nodes(grid.X, time)
        b.triplot(
            xy[:, 0], xy[:, 1] + shift, grid.tri, lw=0.32 if time == 0 else 0.18, c=tone
        )
    b.set(xlim=(-9.4, 9.4), ylim=(-6, 6.15), aspect="equal")
    b.text(0, -3.8, "Maximum closure", ha="center", fontsize=9)
    b.text(-8, 5.5, "Open", fontsize=9)
    # One actual upper half triangle, locally translated to the origin.
    tri = grid.tri[14 * eye.nx + 12]
    old = eye.nodes(grid.X, 0)[tri]
    new = eye.nodes(grid.X, 0.015)[tri]
    origin = old[0]
    old, new = old - origin, new - origin
    # Choose the vertical edge so the swept area remains visible.
    idx = np.where(np.isclose(old[:, 0], np.roll(old[:, 0], -1)))[0][0]
    faces = []
    for points in (old, new):
        u = np.roll(points, -idx, axis=0)
        faces.append(np.array([u[:2].mean(axis=0), u.mean(axis=0)]))
    patch = np.vstack([faces[0], faces[1][::-1]])
    c.fill(*patch.T, color="#f5c989", zorder=3)
    for j, (p, f, tone) in enumerate(
        zip((old, new), faces, (blue, orange), strict=True)
    ):
        c.plot(*p[[0, 1, 2, 0]].T, ls=["--", "-"][j], lw=1, c=tone)
        c.plot(*f.T, c=tone, lw=2, marker="o", ms=4, zorder=4)
        for point, letter in zip(f, "AB", strict=True):
            c.annotate(
                "$" + letter + ["^-", "^+"][j] + "$",
                point,
                xytext=(5, 0 if j == 0 else -6)
                if letter == "A"
                else (-21, -8 if j == 0 else -5),
                textcoords="offset points",
                color=tone,
            )
    for first, last in zip(*faces, strict=True):
        c.annotate(
            "",
            last,
            first,
            arrowprops=dict(arrowstyle="->", color=ink, lw=0.9),
            zorder=5,
        )
    c.annotate(
        "Swept area",
        patch.mean(axis=0),
        xytext=(0.03, 0.39),
        arrowprops=dict(arrowstyle="-", color=ink, lw=0.8),
        zorder=6,
    )
    c.set(xlim=(-0.04, 0.9), ylim=(-0.19, 0.56), aspect="equal")
    d.set(xlim=(0, 1), ylim=(0, 1))
    for y, lab, eq in [
        (0.76, "Zero physical flux", r"$B_i=b_i h_i$"),
        (0.27, "Sealed lid", r"$B_i=0$"),
    ]:
        d.fill_between([0.04, 0.34], y - 0.1, y + 0.1, color="#d9edf5")
        d.fill_between([0.34, 0.47], y - 0.1, y + 0.1, color="#fae3bf")
        d.plot([0.34] * 2, [y - 0.14, y + 0.14], c=blue, ls="--", lw=1.2)
        d.plot([0.47] * 2, [y - 0.14, y + 0.14], c=orange)
        d.annotate(
            "",
            (0.47, y + 0.05),
            (0.34, y + 0.05),
            arrowprops=dict(arrowstyle="->", color=ink),
        )
        d.text(0.405, y + 0.12, "$w_n$", ha="center")
        d.text(0.56, y + 0.07, lab, fontsize=9.5, weight="bold")
        d.text(0.56, y - 0.06, eq, fontsize=12)
        if y < 0.5:
            d.annotate(
                "",
                (0.47, y - 0.05),
                (0.28, y - 0.05),
                arrowprops=dict(arrowstyle="->", color=green),
            )
        d.text(
            0.17,
            y - 0.07,
            r"$Q_n=0$" if y > 0.5 else r"$Q_n=h w_n$",
            ha="center",
            color=green,
        )
    save(fig, "fig1_ale_geometry")


def verify(mms):
    fig = plt.figure(figsize=(7.35, 4.5), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    a, b, c = (
        fig.add_subplot(gs[:, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, 1]),
    )
    panel(a, "a", "Spatial convergence")
    panel(b, "b", "Free-stream geometry")
    panel(c, "c", "Sealed-domain mass")
    for i, r in enumerate(mms):
        a.loglog(
            col(r, "N"),
            col(r, "L2"),
            marker="os"[i],
            ms=5,
            color=colors[i],
            mfc="white",
            label=f"{i + 1}D   final order {r[-1]['order']:.4f}",
        )
    ticks = [8, 16, 32, 64, 128, 256]
    a.set_xticks(ticks, labels=ticks)
    a.minorticks_off()
    a.set(
        xlabel="Subdivisions per axis", ylabel=r"$L^2$ error in $h$", ylim=(3e-7, 0.05)
    )
    a.plot([64, 128, 128, 64], [0.004, 0.004, 0.001, 0.004], lw=1, c=ink)
    a.text(137, 0.00165, "2")
    a.text(86, 0.005, "1")
    a.legend(loc="lower left")
    for i, (file, k) in enumerate(
        [
            ("gate1/gcl", "gcl"),
            ("gate3a/gcl", "gcl"),
            ("gate2/closed", "mass"),
            ("gate3b/closed", "relative_balance"),
        ]
    ):
        ax = b if i < 2 else c
        r = read(file + ".csv")
        y = col(r, k)
        if k == "mass":
            y = abs(y - y[0]) / y[0]
        t = col(r, "t")
        ax.plot(
            t / t[-1],
            y * 1e16,
            lw=0.75,
            marker="os"[i % 2],
            ms=3,
            markevery=max(1, len(t) // 13),
            color=colors[i % 2],
            ls=styles[i % 2],
            label=f"{1 + i % 2}D  max {max(y) * 1e16:.3f}",
        )
    for ax, y, top in [(b, "GCL", 6.6), (c, "Drift", 3.15)]:
        ax.set(ylabel=y + r" ($10^{-16}$)", ylim=(-0.18, top))
        ax.legend(loc="upper center", ncol=2, handlelength=1.2, columnspacing=0.9)
    c.set_xlabel("Fraction of run")
    save(fig, "fig2_gcl_mms")


def stress(one, two):
    fig = plt.figure(figsize=(7.35, 4.8), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    a, b, c = (
        fig.add_subplot(gs[:, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, 1]),
    )
    panel(a, "a", "Strong evaporation")
    panel(b, "b", "Autonomous energy decay")
    panel(c, "c", "Energy identity defect")
    inset = a.inset_axes([0.15, 0.18, 0.34, 0.17])
    for i, g in enumerate(["gate1", "gate3a"]):
        for j, kind in enumerate(["protected", "baseline"]):
            r = read(f"{g}/{kind}.csv")
            t = col(r, "t") * 1e6
            h = col(r, "minimum")
            assert min(h) == [one, two][i][kind]["min_h"]
            for ax in [a, inset]:
                ax.plot(
                    t,
                    h,
                    styles[j],
                    color=colors[i],
                    marker="os"[i],
                    mfc="white",
                    ms=3.8,
                    markevery=2 if ax is a else 1,
                    label=f"{i + 1}D " + ["proposed", "baseline"][j],
                )
    for ax in [a, inset]:
        ax.axhline(0, color=ink, lw=0.8)
        ax.axhspan(-0.008, 0, color="#fce5e3", zorder=-1)
    inset.set(
        xlim=(1.535, 1.615),
        ylim=(-0.004, -0.0028),
        xticks=[1.55, 1.6],
        yticks=[-0.00352, -0.00329],
        yticklabels=["−3.52", "−3.29"],
    )
    inset.tick_params(labelsize=7.5)
    inset.set_facecolor("#fce5e3")
    inset.set_title(r"Negative $h$ ($10^{-3}$)", size=8)
    inset.spines[["right", "top"]].set_visible(True)
    a.set(xlabel=r"Time ($10^{-6}$)", ylabel="Minimum thickness", ylim=(-0.007, 0.063))
    a.legend(ncol=2, columnspacing=0.7, handlelength=1.4, loc="upper center")
    for i, (g, k) in enumerate([("gate2", "balance"), ("gate3a", "defect")]):
        r = read(g + "/energy.csv")
        x = col(r, "t")
        x /= x[-1]
        b.plot(x, col(r, "energy"), color=colors[i], ls=styles[i], label=f"{i + 1}D")
        y = abs(col(r, k))
        c.semilogy(
            x,
            np.where(y > 0, y, np.nan),
            color=colors[i],
            lw=1,
            marker="os"[i],
            ms=2.7,
            ls=styles[i],
        )
        if np.any(y == 0):
            c.plot(
                x[y == 0],
                np.full(sum(y == 0), 0.025),
                "v",
                color=colors[i],
                transform=c.get_xaxis_transform(),
                ms=5,
            )
    b.set_ylabel("Energy $E^n$")
    b.legend(loc="upper right")
    c.set(xlabel="Fraction of run", ylabel=r"$|R_E^n|$")
    save(fig, "fig3_positivity_energy")


def blink(sweep, scale):
    fig = plt.figure(figsize=(7.35, 5.45), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    a, b, c = (
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, :]),
    )
    panel(a, "a", "Film profiles")
    panel(b, "b", "Black-line thinning")
    panel(c, "c", "Conditioning through the blink")
    z = np.load(DATA / "gate2/fields.npz")
    r = read("gate2/blink_E1_Ma1.csv")
    np.testing.assert_array_equal(z["t"], col(r, "t"))
    phases = ["closure", "pause", "opening", "hold"]
    ends = [max(float(row["t"]) for row in r if row["phase"] == ph) for ph in phases]
    for i, (phase, label) in enumerate(
        [("closure", "Peak closure"), ("opening", "Reopened"), ("hold", "End of hold")]
    ):
        j = max(k for k, x in enumerate(r) if x["phase"] == phase)
        h = z["h"][j]
        a.semilogy(
            np.linspace(0, 1, len(h)), h, color=colors[i], ls=styles[i], label=label
        )
    a.set(xlabel=r"$x/L(t)$", ylabel="Thickness", ylim=(0.08, 60))
    a.legend(loc="lower left")
    rates = sorted({v["E"] for v in sweep})
    for v in sweep:
        r = read("gate2/" + v["case"] + ".csv")
        y = col(r, "line")
        assert np.nanmin(y) == v["line_min"]
        mask = np.array([x["phase"] == "hold" for x in r])
        b.plot(
            col(r, "t")[mask],
            y[mask],
            color=colors[rates.index(v["E"])],
            ls="-" if v["Ma"] else "--",
        )
    b.set(xlabel="Cycle time", ylabel="Black-line thickness", ylim=(0.055, 0.27))
    leg = b.legend(
        handles=[
            Line2D([], [], color=colors[i], label=f"{x:g}") for i, x in enumerate(rates)
        ],
        loc="upper left",
        title="$E$",
        handlelength=1.6,
    )
    b.add_artist(leg)
    b.legend(
        handles=[
            Line2D([], [], color=ink, label=x, ls=ls)
            for x, ls in [("0", "--"), ("0.5", "-")]
        ],
        loc="upper right",
        title=r"$\mathrm{Ma}$",
    )
    for start, end, tone, label in zip(
        [0] + ends[:-1],
        ends,
        ["#edf4fa", "#eed5bd", "#f7f9fa", "#e9f5f1"],
        ["Closure", "Pause", "Opening", "Hold"],
        strict=True,
    ):
        c.axvspan(start, end, color=tone, zorder=-2)
        c.text(
            (start + end) / 2,
            0.97,
            label,
            va="top",
            ha="center",
            fontsize=8.5,
            rotation=90 if label == "Pause" else 0,
            transform=c.get_xaxis_transform(),
        )
    r = read("gate3a/scaling.csv")
    for k, label, color in [
        ("raw", "Original", orange),
        ("scaled", "Block transform + Ruiz", blue),
    ]:
        y = col(r, k)
        assert max(y) == scale[k]
        c.semilogy(col(r, "t"), y, c=color, label=label)
        j = np.argmax(y)
        c.scatter(float(r[j]["t"]), y[j], s=25, c=color, zorder=4)
    c.set(
        xlabel="Cycle time",
        ylabel=r"Estimated $\kappa_1$",
        xlim=(0, ends[-1]),
        ylim=(3e3, 4e12),
    )
    c.legend(loc="upper right", bbox_to_anchor=(1, 0.86))
    c.text(
        0.36,
        0.69,
        rf"Peak ratio $\approx {scale['raw'] / scale['scaled']:.0f}\times$",
        transform=c.transAxes,
        fontsize=10,
    )
    save(fig, "fig4_blink")


def contours(data):
    z = np.load(DATA / "gate3c/fields96.npz")
    fig = plt.figure(figsize=(7.6, 5.9))
    axes = [
        fig.add_axes([x, y, 0.335, 0.335 * 7.6 * 8 / 18 / 5.9])
        for y in (0.75, 0.435)
        for x in (0.072, 0.565)
    ]
    profile = fig.add_axes([0.072, 0.08, 0.864, 0.217])
    panel(profile, "e", r"Vertical section at $x=0$")
    for ax, k, tag, title in zip(
        axes,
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
        cap = 20 if k == "closure" else 2
        assert max(h) <= cap + 1e-10
        cs = ax.tricontourf(
            *xy.T, z["tri"], h, levels=np.linspace(0, cap, 51), cmap="viridis"
        )
        cs.set_edgecolor("face")
        cs.set_linewidth(0.05)
        if k in ("closure", "opening"):
            cb = fig.colorbar(
                cs,
                cax=fig.add_axes(
                    [0.419, 0.75, 0.012, 0.192]
                    if k == "closure"
                    else [0.915, 0.435, 0.012, 0.507]
                ),
                ticks=np.linspace(0, cap, 5),
            )
            cb.solids.set_rasterized(False)
            cb.ax.set_title("$h$" if k == "closure" else "$h$ (b–d)", fontsize=9)
        ax.set(xticks=[-8, -4, 0, 4, 8], ylabel="$y$")
        ax.text(
            0.015,
            0.99,
            f"$t={v['t']:.2f}$",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
        )
        if k == "opening":
            for sign, label in [(1, "Upper meniscus"), (-1, "Lower meniscus")]:
                ax.annotate(
                    label,
                    (0, sign * 3.95),
                    (0, sign * 1.22),
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8,
                    arrowprops=dict(arrowstyle="->", color="white", lw=0.8),
                )
        if k not in ("uniform", "hold"):
            continue
        ax.set_xlabel("$x$")
        u = k == "uniform"
        lev = 0.9 if u else 0.2
        ax.tricontour(*xy.T, z["tri"], h, levels=[lev], colors="white", linewidths=0.9)
        ax.annotate(
            f"$h={lev}$",
            xy=(0, 1.06 if not u else 2.06),
            xytext=(3.2, 1.55 if not u else 0.1),
            color="white",
            arrowprops=dict(arrowstyle="-", color="white"),
            fontsize=9,
        )
        m = xy[:, 0] == 0
        y = xy[m, 1]
        assert m.sum() == 65 and np.all(np.diff(y) > 0)
        tone = blue if u else orange
        profile.plot(y, h[m], ls="-" if u else "--", color=tone, label=title)
        h0 = h[m][32]
        profile.scatter(0, h0, c=tone, s=18, zorder=4)
        profile.annotate(
            f"{h0:.4f}", (0, h0), xytext=(6, 5), textcoords="offset points", color=tone
        )
        if u:
            j = np.argmin(h[m][:32])
            profile.annotate(
                "Black-line trough",
                (y[j], h[m][j]),
                (-3.88, 0.14),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=ink),
                fontsize=9,
            )
        else:
            profile.annotate(
                "Focal thinning",
                (0, h0),
                (-1.75, 0.72),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=ink),
                fontsize=9,
            )
    profile.set(
        xlabel="$y$", ylabel="Thickness $h$", ylim=(-0.04, 2.22), xlim=(-4.1, 4.1)
    )
    profile.legend(loc="upper center", ncol=2)
    save(fig, "fig5_palpebral")


def mesh(data):
    fig = plt.figure(figsize=(7.6, 7.75), layout="constrained")
    gs = fig.add_gridspec(4, 2, height_ratios=[0.12, 1, 1, 1])
    top = fig.add_subplot(gs[0, :])
    top.axis("off")
    axes = [fig.add_subplot(gs[i, j]) for i in (1, 2, 3) for j in (0, 1)]
    a, b, c, d, e, f = axes
    for ax, key, title in zip(
        axes,
        "abcdef",
        [
            "Central thinning",
            "Minimum at the center",
            "Paired black-line thickness",
            "Successive changes",
            "Smallest triangle",
            "Time per accepted step",
        ],
        strict=True,
    ):
        panel(ax, key, title)
    levels = data["levels"]
    labs = []
    for i, v in enumerate(levels):
        nx = v["nx"]
        name = {24: "gate3b/focal", 48: "gate3b/fine"}.get(nx, f"gate3c/fine{nx}")
        r = read(name + ".csv")
        m = np.array([x["phase"] == "hold" for x in r])
        t = col(r, "t")
        h = col(r, "center")[m]
        line = np.maximum(col(r, "upper"), col(r, "lower"))[m]
        assert min(h) == v["focal"] and np.nanmin(line) == v["black_line"]
        assert min(col(r, "area")) == v["area_min"]
        labs.append(f"{nx}×{v['ny']}")
        style = dict(color=palette[i], ls=styles[i], lw=1.55)
        a.semilogy(t[m], h, label=labs[-1], **style)
        a.plot(t[m][-1], h[-1], "o", color=palette[i], ms=3)
        c.plot(t[m], line, **style)
        e.semilogy(t, col(r, "area"), **style)
    top.legend(
        *a.get_legend_handles_labels(), ncol=4, loc="center", fontsize=9, handlelength=3
    )
    a.set(ylabel="Central $h$", xlabel="Cycle time")
    c.set(ylabel="Black-line $h$", xlabel="Cycle time")
    e.set(ylabel=r"$\min_K |K|$", xlabel="Cycle time")
    e.text(
        0.96,
        0.045,
        "100% non-negative edges",
        transform=e.transAxes,
        ha="right",
        fontsize=8,
    )
    threshold = data["precursor"]
    for ax in (a, b):
        ax.axhline(threshold, color=ink, ls=":", lw=1)
    a.text(0.03, threshold * 1.15, r"$h_*=0.05$", transform=a.get_yaxis_transform())
    b.axhspan(0.029, threshold, color="#fae9e6")
    b.set(xlim=(-0.48, 3.5), ylim=(0.029, 0.091), ylabel="Minimum $h$", xlabel="Grid")
    b.set_xticks(range(4), labels=labs, fontsize=8)
    b.plot(range(4), col(levels, "focal"), lw=1.1, c=ink)
    for i, v in enumerate(levels):
        y = v["focal"]
        b.plot(
            i,
            y,
            "o",
            ms=6,
            mec=palette[i],
            mfc="white" if y < threshold else palette[i],
            mew=1.5,
        )
        b.annotate(
            f"{y:.4f}",
            (i, y),
            xytext=(0, -13 if i == 0 else 6),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
        )
    b.text(1.22, 0.038, r"Below $h_*=0.05$", fontsize=8.5, c="#913624")
    for key, tone, marker, label in [
        ("focal", blue, "o", "Center"),
        ("black_line", orange, "s", "Black line"),
    ]:
        y = col(levels, key)
        delta = 100 * abs(np.diff(y)) / y[1:]
        np.testing.assert_allclose(delta, 100 * col(levels[1:], key + "_change"))
        d.plot(range(3), delta, marker=marker, c=tone, label=label)
        for i, val in enumerate(delta):
            d.annotate(
                f"{val:.2f}%",
                (i, val),
                xytext=(0, 11 if key == "focal" else -13),
                textcoords="offset points",
                color=tone,
                ha="center",
                fontsize=8.5,
            )
    d.set(
        xlim=(-0.34, 2.34),
        ylim=(-4.5, 38),
        xlabel="Refinement in $x$",
        ylabel="Relative change (%)",
        yticks=[0, 10, 20, 30],
    )
    d.set_xticks(range(3), labels=["24 → 48", "48 → 96", "96 → 192"])
    d.axhline(10, ls=":", c=ink, lw=1)
    d.legend(loc="upper right")
    n = 2 * col(levels, "nodes")
    y = col(levels, "seconds_per_step")
    f.loglog(
        n,
        y[0] * (n / n[0]) ** 1.5,
        ":",
        c=ink,
        label=r"$O(\mathrm{DOF}^{1.5})$ reference",
    )
    f.loglog(n, y, "o-", mfc="white", c=blue, label="Measured")
    f.set_xticks(n, labels=[f"{int(x):,}" for x in n])
    f.minorticks_off()
    f.set(xlabel="Mixed-system DOF", ylabel="Time per step (s)")
    f.legend(loc="upper left")
    save(fig, "fig6_refinement")


def plots(data):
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
            "lines.linewidth": 1.55,
            "figure.constrained_layout.wspace": 0.045,
            "figure.constrained_layout.hspace": 0.06,
        }
    )
    one, two, three, _, five = data
    mms = [
        [r for r in g if r["dt"] == max(x["dt"] for x in g)]
        for g in (one["Gate1B"]["runs"], three["Gate3A_2"]["runs"])
    ]
    geometry()
    verify(mms)
    stress(one["Gate1C"], three["Gate3A_3"])
    blink(two["sweep"], three["Gate3A_0"])
    contours(five)
    mesh(five)
    return mms


def sci(x):
    m, e = f"{x:.3e}".split("e")
    return "$" + m + r"\times 10^{" + str(int(e)) + "}$"


def table(name, caption, blocks, note):
    lines = [
        r"\begin{table*}[!htbp]",
        r"\centering\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\caption{" + caption + "}",
        r"\label{tab:" + name + "}",
    ]
    for index, (head, rows) in enumerate(blocks):
        group = []
        if name.startswith("tab2"):
            group = [
                r"&\multicolumn{2}{c}{Strong evaporation}&\multicolumn{2}{c}{Autonomous energy test}\\ \cmidrule(lr){2-3}\cmidrule(l){4-5}"
            ]
        if len(blocks) > 1:
            titles = (
                ["A. Manufactured solutions", "B. Independent conservation tests"]
                if name.startswith("tab1")
                else [
                    "A. Local minima and changes from the preceding grid",
                    "B. Mesh integrity and cost per accepted step",
                ]
            )
            group = [
                r"\multicolumn{"
                + str(len(head))
                + r"}{@{}l}{\textbf{"
                + titles[index]
                + r"}}\\"
            ]
        lines += [
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l"
            + "r" * (len(head) - 1)
            + r"@{}}",
            r"\toprule",
            *group,
            " & ".join(head) + r" \\",
            r"\midrule",
        ]
        for row in rows:
            assert len(head) == len(row)
            lines.append(" & ".join(map(str, row)) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular*}\par\smallskip"]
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
                    sci(r["L2"]),
                    fmt(r["order"], 4),
                ]
            )
    assert all(
        r["dt"] == 5e-5 and r["end" if i else "t"] == [0.005, 0.0005][i]
        for i, g in enumerate(mms)
        for r in g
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
                    r"$\|h_h-h_{\rm ex}\|_{L^2}$",
                    "Order",
                ],
                rows,
            ),
            (["Domain", "Maximum GCL residual", "Maximum relative mass drift"], errors),
        ],
        r"$N$ counts subdivisions per axis. Both tests use $\Delta t=5\times10^{-5}$, with $T=5\times10^{-3}$ in 1D and $5\times10^{-4}$ in 2D. The free-stream test measures the geometric conservation law (GCL) residual. Mass drift is measured separately on the closed moving domain.",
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
                fmt(v["protected"]["min_h"], 6),
                "$" + fmt(v["baseline"]["min_h"], 6) + "$",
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
                    r"Proposed",
                    r"Baseline",
                    r"$\max_n\Delta E^n$",
                    r"$\max_n |R_E^n|$",
                ],
                tests,
            )
        ],
        r"The first pair reports minimum thickness. The baseline uses consistent mass, arithmetic mobility and unrestricted Newton steps. The last two columns report a separate zero-evaporation test with a non-convex potential. $R_E^n$ denotes the energy identity defect.",
    )
    ref = {v["E"]: v["line_min"] for v in two["sweep"] if not v["Ma"]}
    sweep = [
        [
            fmt(r["E"], 2),
            fmt(r["Ma"], 1),
            fmt(r["line_min"], 5),
            ("+" + percent(r["line_min"] / ref[r["E"]] - 1)) if r["Ma"] else "--",
            fmt(r["line_time"], 3),
            fmt(r["min_c"], 5),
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
                    r"Gain (\%)",
                    r"$t_{\rm line,min}$",
                    r"$c_{\min}$",
                    "Halvings",
                ],
                sweep,
            )
        ],
        r"$E$ is the evaporation rate and $\mathrm{Ma}$ the Marangoni number. Gain is the percentage increase in the minimum relative to $\mathrm{Ma}=0$ at the same $E$, computed before rounding. Minima can occur at different times. $c_{\min}$ is the minimum concentration. Halvings count rejected time steps.",
    )
    mesh_table(five)


def mesh_table(five):
    values, geom = [], []
    for i, v in enumerate(five["levels"]):
        grid = "$" + str(v["nx"]) + r"\times " + str(v["ny"]) + "$"

        def change(x, i=i):
            return r"\textbf{" + percent(x) + "}" if i == 3 else percent(x)

        values.append(
            [
                grid,
                f"{2 * v['nodes']:,}",
                fmt(v["black_line"], 5),
                change(v["black_line_change"]),
                fmt(v["focal"], 5),
                change(v["focal_change"]),
            ]
        )
        geom.append(
            [
                grid,
                f"{v['triangles']:,}",
                sci(v["area_min"]),
                sci(v["all_k_min"]),
                fmt(v["nonnegative_pct"], 0),
                fmt(v["seconds_per_step"], 4),
                fmt(v["factor"], 2),
            ]
        )
    table(
        "tab4_2d_mesh_perf",
        "Spatial refinement and cost under focal evaporation.",
        [
            (
                [
                    "Grid",
                    "DOF",
                    r"$h_{\rm line}$",
                    r"Change (\%)",
                    r"$h_{\rm focus}$",
                    r"Change (\%)",
                ],
                values,
            ),
            (
                [
                    "Grid",
                    "Triangles",
                    r"$\min |K|$",
                    r"$\min k_{ij}$",
                    r"Edges (\%)",
                    "s/step",
                    "Ratio",
                ],
                geom,
            ),
        ],
        r"DOF counts two unknowns per node. Changes use the finer value as denominator. Bold marks the final comparison. Only the coarsest central minimum is below $h_*=0.05$. The edges column reports the percentage with $k_{ij}\geq0$. Time ratios compare successive grids and exclude condition estimates.",
    )


def main():
    for folder in ["figures", "tables"]:
        (PAPER / folder).mkdir(parents=True, exist_ok=True)
    data = base.load()
    tables(data, plots(data))
    manifest(base.PAPER)


if __name__ == "__main__":
    main()
