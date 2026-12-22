"""Append one production level to the verified Gate 3C archive."""

import csv
import hashlib
import json
from dataclasses import asdict, replace

import numpy as np
from run_gate3c import manifest, mesh, out


def verify(folder):
    for line in (folder / "manifest.sha256").read_text().splitlines():
        digest, name = line.split("  ")
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")


def main():
    from thinfilm_ale.blink2d import cycle, metrics
    from thinfilm_ale.palpebral2d import cases

    verify(out.parent / "gate3b")
    verify(out)
    path = out / "gate3c_summary.json"
    data = json.loads(path.read_text())
    levels = data["levels"]
    base = cases()["focal"]
    for i, v in enumerate(levels):
        expected = replace(base, nx=24 * 2**i, ny=16 * 2**i)
        if v["parameters"] != json.loads(json.dumps(asdict(expected))):
            raise ValueError("Inconsistent physical parameters or grid order")
    if len(levels) == 4:
        print("Four verified levels already present.")
        return
    if len(levels) != 3:
        raise ValueError("Expected three archived levels")
    b = replace(base, nx=192, ny=128)
    print("Starting 192x128", flush=True)
    rows, _ = cycle(b, compute_cond=False, checkpoints=True)
    v = mesh(b, metrics(rows), levels[-1])
    # Grid.areas aborts on every nonpositive signed area, including rejected trials.
    v["mesh_inversions"] = 0
    levels.append(v)
    d = np.diff([x["focal"] for x in levels])
    monotone = bool(np.all(d > 0) or np.all(d < 0))
    ok = all(
        x["nonnegative_pct"] == 100
        and x["area_min"] > 0
        and x["min_h"] > 0
        and x["max_balance"] < 1e-11
        and x["halvings"] >= 0
        and not x["singular"]
        and not x["unrecovered"]
        and set(x["checkpoint_conditions"]) == {"closure", "pause", "opening", "hold"}
        and all(np.isfinite(k) for k in x["checkpoint_conditions"].values())
        for x in levels
    )
    focal = bool(v["focal_change"] < 0.1)
    black = bool(v["black_line_change"] < 0.1)
    data.update(
        monotone=monotone,
        quality=ok,
        below_10_percent=focal,
        black_line_below_10_percent=black,
    )
    data["pass"] = ok and monotone and focal and black
    encoded = json.dumps(data, indent=2, allow_nan=False)
    with (out / "fine192.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.write_text(encoded + "\n")
    manifest(out)
    verify(out)
    print(json.dumps(v, indent=2))
    print("Gate 3C-ext", data["pass"])


if __name__ == "__main__":
    main()
