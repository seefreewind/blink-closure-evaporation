"""Controlled comparison on the accepted time grid of the Gate 2 refined run."""

import csv
from pathlib import Path

from .blink1d import Blink, Mesh, Params, advance, black_line
from .solver1d import NewtonFailure


def replay():
    b = Blink(n=64)
    state = b.initial()
    path = Path(__file__).resolve().parents[2] / "results/gate2/refined.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    with path.with_name("rejections.csv").open() as f:
        probes = [x for x in csv.DictReader(f) if x["case"] == "refined"]
    log = []
    for prev, item in zip(rows[:-1], rows[1:], strict=True):
        g = Mesh(b.n, float(prev["L"]), float(item["L"]), float(item["dt"]))
        stats = []
        params = Params(A=b.A, precursor=0.05, pin=b.men, closed=True, tolerance=5e-8)
        # Re-evaluate rejected trial systems without committing the trial states.
        for trial in probes:
            if trial["t"] == prev["t"]:
                dt = float(trial["attempt_dt"])
                test = Mesh(b.n, g.old, b.length(float(prev["t"]) + dt), dt)
                try:
                    advance(state, test, params, b, stats)
                except NewtonFailure:
                    pass
        state, it, res = advance(state, g, params, b, stats)
        log.append(
            dict(
                t=float(item["t"]),
                raw=max(x[0] for x in stats),
                scaled=max(x[1] for x in stats),
                line=black_line(state[0], g.new)["line"],
                reference=float(item["line"]) if item["line"] else None,
                iterations=it,
                residual=res,
            )
        )
    return log
