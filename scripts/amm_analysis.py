"""Regenerate the AMM comparison and check hold balances from saved time series."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
d = root / "results/amm"
out = root / "paper/revised"
for kind in ["figures", "tables"]:
    (out / kind).mkdir(parents=True, exist_ok=True)


def read(f):
    with f.open() as stream:
        return [
            {k: float(v) for k, v in row.items() if v and k != "phase"}
            for row in csv.DictReader(stream)
        ]


data = {}
failed = []
for f in sorted(d.rglob("hold_*.csv")):
    for r in read(f):
        key = (f.parent.name == "matched", r["nx"], r["closure"], r["peak"], r["width"])
        data.setdefault(key, []).append(r)
for key, rr in data.items():
    for i, r in enumerate(rr):
        assert i == r["k"] and r["hmin"] > 0 and abs(r["mass"]) < 1e-8
        assert abs(r["removed"] - r["time"] * (0.02 + r["peak"])) < 1e-12
        assert abs(r["center"] - rr[0]["center"] + r["removed"] - r["supply"]) < 1e-6
    if rr[-1]["time"] < (0.15 if key[0] else 0.2) - 1e-8:
        failed.append((key, len(rr)))
print("runs, failures", len(data), failed)
print(
    "max defects",
    *[max(abs(r[k]) for rr in data.values() for r in rr) for k in ["mass", "defect"]],
)
assert len(data) == 95 and len(failed) == 4


def at(n, c, e, s, paired=False):
    return next(r for r in data[paired, n, c, e, s] if abs(r["time"] - 0.15) < 1e-9)


widths = [0.8, 1.4, 2.0]
closures = [30, 50, 70, 90, 95]


def fixed(n, c, e):
    return [at(n, c, e, s) for s in widths]


for n, cc, ee in [(48, closures, [2, 4, 6]), (96, [30, 90, 95], [4, 6])]:
    for c in cc:
        for e in ee:
            assert np.all(np.diff([r["center"] for r in fixed(n, c, e)]) < 0)


def paired(n, c):
    a = [at(n, c, 6, s, True) for s in widths]
    b = [a[0]] + [
        v[-1]
        for (m, i, k, e, s), v in sorted(data.items(), key=lambda item: item[0][-1])
        if m and i == n and k == c and 0 < e < 6
    ]
    assert len(b) == 3 and np.ptp([r["total_removed"] for r in b]) < 1e-10
    assert np.all(np.diff([r["center"] for r in b]) > 0)
    return a, b


rows = []
for n in [48, 96]:
    for c in [30, 90]:
        a, b = paired(n, c)
        vals = [
            a[0]["center"],
            a[-1]["center"],
            b[-1]["center"],
            a[0]["supply"],
            a[-1]["supply"],
            b[-1]["supply"],
        ]
        print(n, c, vals)
        rows.append(f"{n} & {c} & " + " & ".join(f"{v:.4f}" for v in vals) + r" \\")
(out / "tables/tab8_width.tex").write_text(
    r"""\begin{table}[htbp]
\centering\small
\caption{Center thickness and cumulative pressure supply at $\tau=0.15$. The narrow reference N has $(E_{\rm spot},\sigma_s)=(6,0.8)$. P and Q have width 2 and match its peak and integrated excess loss, respectively.}
\label{tab:paired}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}rrrrrrrr@{}}
\toprule
$N_x$ & Closure (\%) & $h_N$ & $h_P$ & $h_Q$ & $R_N$ & $R_P$ & $R_Q$\\
\midrule
"""
    + "\n".join(rows)
    + r"""
\bottomrule
\end{tabular*}
\par\smallskip\raggedright\footnotesize
The $48\times32$ runs use $\Delta t=0.005$ and the $96\times64$ runs use $0.01$. Compare columns within each row. Separate one-factor checks use the $48\times32$ runs at $0.01$.
\end{table}
"""
)
plt.rcParams.update(
    {
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
fig, ax = plt.subplots(2, 2, figsize=(7.25, 5.5), layout="constrained")
colors = ["#00756c", "#545699", "#b54c20"]
for j, c in enumerate([30, 90]):
    a, b = paired(96, c)
    t = ax[0, j]
    for rr, col, label, marker in [
        (a, colors[0], "Fixed peak", "o"),
        (b, colors[2], "Fixed total", "s"),
    ]:
        t.plot(
            widths,
            [r["center"] for r in rr],
            marker=marker,
            color=col,
            label=label,
            ms=5,
        )
    t.set(ylim=(0, 1.4), xticks=widths, xlabel="Spot width", ylabel="Center thickness")
    t.set_title(f"({chr(97 + j)})  {c}% closure", loc="left", weight="bold")
    t.legend(frameon=False, fontsize=8, loc="upper left" if j == 0 else "lower left")
for j, (key, label) in enumerate(
    [("center", "Center thickness"), ("supply", "Net pressure supply")]
):
    t = ax[1, j]
    for s, col, m in zip(widths, colors, "os^", strict=True):
        t.plot(
            closures,
            [at(48, c, 6, s)[key] for c in closures],
            marker=m,
            color=col,
            label=str(s),
            ms=4,
        )
    t.set(xticks=closures, xlabel="Closure (%)", ylabel=label)
    t.set_title(
        ["(c)  Retained film", "(d)  Redistribution"][j], loc="left", weight="bold"
    )
    if j == 0:
        t.legend(frameon=False, title="Width", fontsize=8, loc="lower right")
    else:
        t.axhline(0, color="0.3", lw=0.6, ls="--")
for t in ax.flat:
    t.grid(axis="y", color="#dbe2e5", lw=0.55)
    t.set_axisbelow(True)
for ext in ["pdf", "png"]:
    fig.savefig(out / f"figures/fig7_width.{ext}", dpi=300)

# A scale comparison, not a dimensional reconstruction of the blink.
with (d / "scale.csv").open("w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(
        [
            "closure",
            "peak",
            "width",
            "h_open",
            "h_at_015",
            "equivalent_nm_per_s",
            "sink_nm_per_s",
        ]
    )
    for c in [30, 90]:
        for e, s in [(0, 1.4), (6, 0.8), (6, 1.4), (6, 2)]:
            h0 = data[False, 96, c, e, s][0]["center"]
            r = at(96, c, e, s)
            scale = 3282 / h0 / (0.75 * 6.1)
            wr.writerow(
                [
                    c,
                    e,
                    s,
                    h0,
                    r["center"],
                    (h0 - r["center"]) * scale,
                    r["removed"] * scale,
                ]
            )
