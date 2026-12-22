"""Independent balance and endpoint checks for the fast exchange study."""

import csv
from pathlib import Path

from thinfilm_ale.palpebral2d import Eye

root = Path(__file__).resolve().parents[1]
d = root / "results/fast"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check(n, pct, level, exchange):
    name = f"fast_{n}_{pct}_1_{level}_exchange{exchange}"
    motion = read(d / (name + "_motion.csv"))
    grid = Eye(nx=n, ny=n * 2 // 3).grid()
    area = grid.areas(Eye().nodes(grid.X, 0)).sum()
    m0 = float(motion[0]["mass0"])
    assert abs(float(motion[-1]["t"]) - 0.34 / 30.5) < 1e-12
    assert all(float(r["area"]) > 0 and float(r["kmin_all"]) >= -1e-12 for r in motion)
    balance = max(
        abs(float(r["mass"]) - m0 + area * exchange / 100 * (1 - float(r["aperture"])))
        for r in motion
    )
    assert balance < 1e-8
    hold = read(d / (name + ".csv"))
    accepted = [r for r in hold if r["status"] == "ok"]
    ends = [r for r in accepted if abs(float(r["time"]) - 0.15) < 1e-12]
    assert len(ends) == 7
    min_h = min(float(r["minimum"]) for r in motion + accepted)
    balance = max(balance, max(abs(float(r["mass_error"])) for r in accepted))
    assert min_h > 0 and balance < 1e-8
    h = [float(r["center"]) for r in ends]
    assert h[4] < h[3] < h[2] < h[5] < h[6]
    h0 = float(motion[-1]["center"])
    assert all(
        abs(float(r["center"]) - h0) < 1e-11 for r in hold if r["status"] == "start"
    )
    retries = sum(int(r["retries"]) for r in motion) + len(hold) - len(accepted) - 7
    print(name, min_h, balance, max(float(r["gcl"]) for r in motion), retries, h0, h)
    return [n, pct, level, h0, h[2], h[4], h[6], h[4] - h[2], h[6] - h[2]]


if __name__ == "__main__":
    lines = []
    for pct in (30, 90):
        for n in (48, 96):
            for level in (1, 2):
                row = check(n, pct, level, 100)
                lines.append(
                    " & ".join(
                        [str(x) for x in row[:3]]
                        + [f"\u0024{x:.4f}\u0024" for x in row[3:]]
                    )
                    + r" \\"
                )
    for n in (48, 96):
        check(n, 90, 1, 50)
    out = root / "paper/revised/tables"
    out.mkdir(parents=True, exist_ok=True)
    (out / "tab10_fast.tex").write_text(
        r"""\begin{table}[htbp]
\centering\small
\caption{Fast lid motion with exchange thickness $b=1$. Center thickness at reopening ($h_0$) and at $\tau=0.15$ for the narrow reference N and broad patches P and Q at equal peak and equal total loss. Level 2 halves both step caps.}
\label{tab:fast}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}rrrrrrrrr@{}}
\toprule
$N_x$ & Closure (\%) & Level & $h_0$ & N & P & Q & P$-$N & Q$-$N\\
\midrule
"""
        + "\n".join(lines)
        + r"""
\bottomrule
\end{tabular*}
\end{table}
"""
    )
