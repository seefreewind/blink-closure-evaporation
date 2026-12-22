"""Check saved branches and generate the common-step comparison."""

import csv
from pathlib import Path

root = Path(__file__).resolve().parents[1]
d = root / "results/refinement"
out = root / "paper/revised/tables"
out.mkdir(parents=True, exist_ok=True)


def read(f):
    with f.open() as data:
        return list(csv.DictReader(data))


def check(rows, field):
    active = [r for r in rows if float(r["peak"]) > 0]
    fixed = max(float(r["peak"]) for r in active)
    order = sorted(
        active,
        key=lambda r: (
            -float(r["width"]) if float(r["peak"]) == fixed else float(r["width"])
        ),
    )
    a, b, c, e, f = [float(r["center"]) for r in order]
    assert a < b < c < e < f
    if field == "time":
        assert max(abs(float(r["mass"])) for r in rows) < 1e-8
        assert max(abs(float(r["defect"])) for r in rows) < 1e-6
        losses = [float(r["total_removed"]) for r in order[2:]]
        assert max(losses) - min(losses) < 1e-10
    return a - c, f - c


def matched(file):
    data = read(file)
    times = sorted({float(r["time"]) for r in data if float(r["time"]) > 0})
    assert times[-1] == 0.15
    for t in times:
        rows = [r for r in data if float(r["time"]) == t]
        dp, dq = check(rows, "time")
    ctrl = next(float(r["supply"]) for r in rows if not float(r["peak"]))
    active = [r for r in rows if float(r["peak"])]
    delta = [float(r["supply"]) - ctrl for r in active]
    assert min(delta) > 0
    ratios = [x / (0.15 * float(r["peak"])) for x, r in zip(delta, active, strict=True)]
    if file.name.startswith("contrast"):
        print(
            "nm/s",
            [
                (float(data[0]["center"]) - float(r["center"])) * 3282 / (30.5 * t)
                for r in active
            ],
        )
    print(file.name, len(times), dp, dq, ctrl, delta, ratios)
    return dp, dq


orig = {}
for f in sorted((d.parent / "amm/matched").glob("hold*.csv")):
    orig[f.stem] = matched(f)
for pct in (30, 90):
    matched(d / f"contrast_hold_48_{pct}.csv")
lines = []
for n, denoms in [(48, [100, 200, 400]), (96, [100, 200])]:
    for denom in denoms:
        line = [str(n), str(1 / denom)]
        for pct in (30, 90):
            if n == 96 and denom == 100:
                vals = orig[f"hold_{n}_{pct}"]
            else:
                rows = read(d / f"run_{n}_{pct}_{denom}.csv")
                vals = check([r for r in rows if float(r["target"]) == 0.15], "target")
                assert all(
                    float(r["minimum"]) > 0 and abs(float(r["mass_error"])) < 1e-8
                    for r in rows
                    if r["status"] == "ok"
                )
            line.extend(f"${v:+.4f}$" for v in vals)
        lines.append(" & ".join(line) + r" \\")
print(*lines, sep="\n")
for f in sorted(d.glob("run_*30*.csv")):
    print(
        f.name,
        [
            (r["width"], r["target"], r["local_budget"])
            for r in read(f)
            if r["status"] != "ok"
        ],
    )
for f in sorted(d.glob("clock*.csv")):
    rows = read(f)
    print(f.name, rows[-1]["status"], len(rows))
(out / "tab9_refinement.tex").write_text(
    r"""\begin{table}[htbp]
\centering\small
\caption{Broad minus narrow center thickness at $\tau=0.15$ under equal peak ($P-N$) and equal integrated loss ($Q-N$). Both closures use the same step cap during motion and the indicated fixed step during the hold.}
\label{tab:refine}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}rrrrrr@{}}
\toprule
 & & \multicolumn{2}{c}{30\% closure} & \multicolumn{2}{c}{90\% closure}\\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
$N_x$ & $\Delta t$ & $P-N$ & $Q-N$ & $P-N$ & $Q-N$\\
\midrule
"""
    + "\n".join(lines)
    + r"""
\bottomrule
\end{tabular*}
\end{table}
"""
)
