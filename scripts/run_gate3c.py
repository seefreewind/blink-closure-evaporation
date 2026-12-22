"""Extend the two archived focal runs without changing their timing or inputs."""

import csv
import hashlib
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))

out = root / "results/gate3c"


def mesh(b, v, prev=None):
    data = dict(
        nx=b.nx,
        ny=b.ny,
        nodes=(b.nx + 1) * (b.ny + 1),
        triangles=2 * b.nx * b.ny,
        nonnegative_pct=100 * (1 - v["max_negative_fraction"]),
        **v,
    )
    data["parameters"] = asdict(b)
    for k in ("black_line", "focal"):
        data[k + "_change"] = abs(v[k] - prev[k]) / v[k] if prev else None
    data["factor"] = v["seconds_per_step"] / prev["seconds_per_step"] if prev else None
    return data


def manifest(folder):
    with (folder / "manifest.sha256").open("w") as f:
        for p in sorted(folder.rglob("*")):
            if (
                p.is_file()
                and p.name != "manifest.sha256"
                and not p.name.startswith("._")
            ):
                f.write(
                    f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(folder)}\n"
                )


def main():
    from thinfilm_ale.blink2d import cycle, metrics
    from thinfilm_ale.palpebral2d import cases

    out.mkdir(exist_ok=True, parents=True)
    old = root / "results/gate3b"
    for line in (old / "manifest.sha256").read_text().splitlines():
        digest, name = line.split("  ")
        assert digest == hashlib.sha256((old / name).read_bytes()).hexdigest()
    archive = json.loads((old / "gate3b_summary.json").read_text())
    levels = []
    for key in ("focal", "fine"):
        b = cases()[key]
        v = archive["runs"][key]
        assert v["parameters"] == json.loads(json.dumps(asdict(b))) and v["pass"]
        levels.append(mesh(b, v, levels[-1] if levels else None))
    fine = replace(b, nx=96, ny=64)
    rows, snaps = cycle(fine, compute_cond=False, checkpoints=True)
    with (out / "fine96.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    v = metrics(rows)
    levels.append(mesh(fine, v, levels[-1]))
    print("Focal minimum", v["focal"], flush=True)
    # Uniform and focal states coincide up to the interblink. Restart only the
    # evaporation interval for the paired uniform panel on the identical grid.
    from scipy.sparse import diags

    from thinfilm_ale.mesh2d import Geometry
    from thinfilm_ale.solver2d import Params, step

    grid = fine.grid()
    x, h, tri, t = snaps["opening"]
    p = np.zeros_like(h)
    g0 = grid.mass(grid.areas(x), False).diagonal()
    m0 = g0 @ h
    loss = 0.0
    c = Params(A=fine.A, precursor=0.05, pin=fine.men, closed=True, tolerance=2e-9)
    for r in rows:
        if r["phase"] != "hold":
            continue
        g = Geometry(grid, x, x, r["dt"])
        g.adv = g.adv - diags(g.boundary)
        g.lids = (grid.X[:, 1] == 0) | (grid.X[:, 1] == 1)
        h, p, _ = step(h, p, g, c, -fine.E, [], False)
        loss += g.dt * fine.E * sum(g0)
        assert min(h) > 0 and abs(g0 @ h - m0 + loss) < 1e-11
    snaps["uniform"] = (x, h, tri, rows[-1]["t"])
    fields = {"tri": tri}
    summary = {}
    for name in ("closure", "opening", "uniform", "hold"):
        xx, u, _, t = snaps[name]
        fields[name + "_xy"] = xx
        fields[name + "_h"] = u
        summary[name] = dict(t=t, minimum=min(u), maximum=max(u), center=u[len(u) // 2])
    np.savez_compressed(out / "fields96.npz", **fields)
    assert summary["hold"]["center"] == v["focal"]
    d = np.diff([z["focal"] for z in levels])
    monotone = bool(np.all(d > 0) or np.all(d < 0))
    ok = all(
        z["nonnegative_pct"] == 100
        and z["area_min"] > 0
        and z["min_h"] > 0
        and z["max_balance"] < 1e-11
        and len(z["checkpoint_conditions"]) == 4
        for z in levels
    )
    target = v["focal"] > 0 and levels[-1]["focal_change"] < 0.1
    data = dict(
        levels=levels,
        fields=summary,
        uniform_balance=abs(g0 @ h - m0 + loss),
        precursor=archive["precursor"],
        compute_cond=False,
        denominator="finer grid",
        monotone=monotone,
        below_10_percent=bool(target),
        quality=bool(ok),
        **{"pass": bool(monotone and target and ok)},
    )
    (out / "gate3c_summary.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    manifest(out)
    print("Gate 3C", data["pass"])


if __name__ == "__main__":
    main()
