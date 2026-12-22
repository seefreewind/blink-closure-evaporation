"""Run paired exploratory cases with identical initial surface mass."""

import argparse
import csv
from pathlib import Path

from thinfilm_ale.solver1d import NewtonFailure
from thinfilm_ale.surface2d import cycle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nx", type=int, default=30)
    parser.add_argument("--out", type=Path, default=Path("results/phase6"))
    parser.add_argument(
        "--weak-only",
        action="store_true",
        help="Run only Ma=0.005 after the primary paired experiment",
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.nx == 30 and not args.weak_only:
        try:
            pilot = cycle(args.nx, 0.5, "smooth")
            status = f"Completed {len(pilot)} steps. Final center {pilot[-1]['center']}"
        except NewtonFailure as exc:
            status = str(exc)
        (args.out / "pilot_30.txt").write_text(status + "\n")
    for profile in ("smooth", "spot"):
        for ma in (0.005,) if args.weak_only else (0.0, 0.05, 0.005):
            path = args.out / f"surface_{args.nx}_{profile}_{ma:g}.csv"
            if path.exists():
                raise FileExistsError(path)
            rows = cycle(args.nx, ma, profile)
            print(
                path,
                len(rows),
                rows[-1]["center"],
                max(abs(x["defect"]) for x in rows),
                flush=True,
            )
            with path.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    main()
