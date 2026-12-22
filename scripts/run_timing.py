"""Within-machine repeats on separate meshes, including full matched solves."""

import argparse
import json
import os
import platform
import subprocess
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from thinfilm_ale.blink2d import cycle, metrics
from thinfilm_ale.comparison import run, variants
from thinfilm_ale.palpebral2d import cases


def environment():
    def machine(name):
        if platform.system() == "Darwin":
            return subprocess.check_output(["sysctl", "-n", name], text=True).strip()
        return platform.processor() if name == "machdep.cpu.brand_string" else None

    return dict(
        cpu=machine("machdep.cpu.brand_string"),
        ram=machine("hw.memsize"),
        os=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        blas=np.__config__.CONFIG["Build Dependencies"]["blas"]["name"],
        threads={
            k: os.environ.get(k)
            for k in [
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            ]
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/phase6"))
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    if (out / "timing.json").exists():
        raise FileExistsError("choose a new --out directory")
    results = dict(environment=environment(), blink=[], smooth=[])
    # One warm-up per configuration. Reverse order on alternate traversals.
    for rep in range(4):
        for nx in [30, 60] if rep % 2 else [60, 30]:
            b = replace(cases()["focal"], nx=nx, ny=nx * 2 // 3)
            rows, _ = cycle(b, compute_cond=False, checkpoints=False)
            m = metrics(rows)
            assert m["min_h"] > 0 and m["max_balance"] < 1e-11
            results["blink"].append(
                dict(
                    rep=rep,
                    nx=nx,
                    steps=m["steps"],
                    seconds=m["seconds_per_step"],
                    focus=m["focal"],
                )
            )
            print("blink", rep, nx, m["seconds_per_step"], flush=True)
    for rep in range(4):
        for dim in (1, 2):
            for mode, c in list(variants())[:: 1 if rep % 2 else -1]:
                start = perf_counter()
                log, stat = run(dim, "smooth", c)
                elapsed = perf_counter() - start
                assert stat["status"] == "positive"
                results["smooth"].append(
                    dict(
                        rep=rep,
                        dim=dim,
                        mode=mode,
                        seconds=elapsed,
                        steps=len(log),
                        error=stat["L2"],
                    )
                )
    (out / "timing.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
