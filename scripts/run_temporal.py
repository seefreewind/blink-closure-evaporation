"""Additional blink cycles, keeping the Gate 3C archive read-only."""

import argparse
import csv
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

from run_gate3c_ext import verify

from thinfilm_ale.blink2d import cycle, metrics
from thinfilm_ale.palpebral2d import cases

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("nx", type=int, choices=[96, 192])
    p.add_argument("factor", type=int, choices=[2, 4, 8])
    p.add_argument("--out", type=Path, default=ROOT / "results/phase6")
    args = p.parse_args()
    archive = ROOT / "results/gate3c"
    verify(archive)
    level = next(
        x
        for x in json.loads((archive / "gate3c_summary.json").read_text())["levels"]
        if x["nx"] == args.nx
    )
    b = replace(cases()["focal"], nx=args.nx, ny=args.nx * 2 // 3)
    assert json.loads(json.dumps(asdict(b))) == level["parameters"]
    b = replace(b, dt=b.dt / args.factor)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"time_{args.nx}_{args.factor}"
    if path.with_suffix(".json").exists():
        sys.exit(f"Use --out to avoid overwriting {path}")
    print("Starting", b, flush=True)
    rows, _ = cycle(b, compute_cond=False, checkpoints=False)
    stats = metrics(rows)
    with path.with_suffix(".csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    report = dict(parameters=asdict(b), metrics=stats)
    path.with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(stats, flush=True)
    assert (
        stats["min_h"] > 0
        and stats["max_balance"] < 1e-11
        and stats["all_k_min"] >= 0
        and stats["area_min"] > 0
    )


if __name__ == "__main__":
    main()
