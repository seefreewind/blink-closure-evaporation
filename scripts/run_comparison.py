"""Factorial controls, plus matched accuracy and capillary decay."""

import argparse
import json
from pathlib import Path

from thinfilm_ale.comparison import run, variants


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/phase6"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for case in ("stress", "smooth", "decay"):
        for dim in (1, 2):
            for mode, c in variants():
                log, status = run(dim, case, c)
                item = dict(
                    case=case,
                    dimension=dim,
                    mode=mode,
                    steps=len(log),
                    history=log,
                    **status,
                )
                if log:
                    item.update(
                        minimum=min(x["minimum"] for x in log),
                        max_balance=max(x["balance"] for x in log),
                        updates=sum(x["iterations"] for x in log),
                    )
                    if case == "decay":
                        item.update(
                            max_dE=max(x["dE"] for x in log),
                            max_defect=max(abs(x["defect"]) for x in log),
                        )
                results.append(item)
                print(
                    case,
                    dim,
                    mode,
                    status["status"],
                    len(log),
                    item.get("minimum"),
                    item.get("L2"),
                    flush=True,
                )
    (out / "comparisons.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
