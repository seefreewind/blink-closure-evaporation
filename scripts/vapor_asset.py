"""Audit paired branches and plot the vapor transfer experiment."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
d = root / "results/vapor"
out = root / "paper/revised/figures"
out.mkdir(parents=True, exist_ok=True)
groups = defaultdict(lambda: defaultdict(list))
air = water = 0
for path in sorted(d.glob("gas*.csv")):
    with path.open() as f:
        for r in csv.DictReader(f):
            key = (path.stem, *(float(r[a]) for a in ["L", "rh", "chi", "ref"]))
            groups[key][r["case"]].append(
                {k: float(v) for k, v in r.items() if k != "case"}
            )
            air = max(air, abs(float(r["outlet_error"])))
            water = max(water, abs(float(r["mass_error"])))
            assert float(r["minimum"]) > 0
print(len(groups), air, water)
assert len(groups) == 13 and air < 1e-7 and water < 1e-8
for key, G in groups.items():
    assert set(G) == set("UNQ" if key[1] == 2 else "UNPQ")
    assert all(abs(t[-1]["t"] - 0.15) < 1e-10 for t in G.values())
    assert abs(G["Q"][0]["total"] - G["N"][0]["total"]) < 1e-8
    if "P" in G:
        assert abs(G["P"][0]["flux"] - G["N"][0]["flux"]) < 1e-8
    change = {k: v[-1]["center"] - G["N"][-1]["center"] for k, v in G.items()}
    assert change["Q"] > 0 > change.get("P", -1)
    print(key, change.get("P"), change["Q"], G["N"][-1]["volume"])
fig, axs = plt.subplots(2, 2, figsize=(9, 6.6), layout="constrained")
a, b, c, e = axs.flat
colors = ["#136782", "#b64a21", "#564596"]
for L, color in zip(["0.5", "1", "2"], colors, strict=True):
    x, y, t = np.loadtxt(d / f"scan_{L}_0.4_0.1_1.2.csv", skiprows=1, delimiter=",").T
    a.semilogx(x[1:], y[1:] / t[1:], lw=2, color=color, label=f"L = {L}")
a.axhline(1, color="0.3", ls="--")
a.set(xlabel="Broad-patch conductance amplitude", ylabel="Broad / narrow center flux")
a.legend(frameon=False, fontsize=9)
for filename, label, color in zip(
    ["scan_2_0.4_0.1_1.2", "depth_48_12", "depth_96_12"],
    ["48 × 32 × 6", "48 × 32 × 12", "96 × 64 × 12"],
    colors,
    strict=True,
):
    x, y, t = np.loadtxt(d / f"{filename}.csv", skiprows=1, delimiter=",").T
    assert max(y) < t[0]
    b.semilogx(x[1:], y[1:] / t[1:], lw=2, color=color, label=label)
b.axhline(1, color="0.3", ls="--")
b.set(
    xlim=(1, 1e4),
    ylim=(0.85, 1.015),
    xlabel="Broad-patch conductance amplitude",
    ylabel="Flux ratio at L = 2",
)
b.legend(frameon=False, fontsize=8, loc="lower right")
G = groups["gas_48_6_1_90", 1, 0.4, 0.1, 1.2]
for k, color, label in zip(
    "PQ", colors[:2], ["Center matched", "Total matched"], strict=True
):
    c.plot(
        [0] + [r["t"] for r in G[k]],
        [0]
        + [
            1000 * (r["center"] - v["center"])
            for r, v in zip(G[k], G["N"], strict=True)
        ],
        color=color,
        lw=2,
        label=label,
    )
c.axhline(0, color=".5", lw=0.8)
c.legend(frameon=False, fontsize=9)
c.set(xlabel="Time after reopening", ylabel="Thickness difference × 1000")
for i, (k, color, title) in enumerate(
    zip(
        ["cumulative", "supply", "center"],
        colors,
        ["Removal saving", "Supply change", "Net change"],
        strict=True,
    )
):
    values = [
        (G[v][-1][k] - G["N"][-1][k]) * 1000 * (-1 if i == 0 else 1) for v in "PQ"
    ]
    e.bar(np.arange(2) + (i - 1) * 0.23, values, 0.22, label=title, color=color)
e.set_xticks([0, 1], ["Center matched", "Total matched"])
e.axhline(0, color=".3", lw=0.8)
e.set(ylabel="Budget difference × 1000", ylim=(-10, 20))
e.legend(frameon=False, fontsize=8, loc="upper left")
for ax, title in zip(
    axs.flat,
    [
        "(a)  Initial transfer",
        "(b)  Thick gas layer",
        "(c)  Broad minus narrow",
        "(d)  Endpoint balance",
    ],
    strict=True,
):
    ax.set_title(title, loc="left", weight="bold", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9)
fig.savefig(out / "fig8_vapor.pdf")
