"""Two-dimensional closed ALE cycle with evaporation during the open hold."""

from time import perf_counter

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu

from .diagnostics import condition
from .linalg import ruiz
from .mesh2d import Geometry
from .params import Params
from .solver1d import NewtonFailure
from .solver2d import step, system


def troughs(h, b):
    z = h.reshape(b.ny + 1, b.nx + 1)
    mid = z[b.ny // 2, b.nx // 2]
    vals = dict(center=mid)
    for side, a in [("lower", z), ("upper", z[::-1])]:
        a = a[: b.ny // 4 + 2, b.nx // 4 : 3 * b.nx // 4 + 1]
        lo = a[1:-1]
        mask = (lo < a[:-2]) & (lo < a[2:])
        vals[side] = float(lo[mask].min()) if mask.any() else None
        vals[side + "_coverage"] = mask.any(axis=0).mean()
    return vals


def cycle(b, compute_cond=False, checkpoints=True, *, arithmetic=None, exchange=0.0):
    grid = b.grid()
    s = grid.X[:, 1]
    h = 1 + (b.men - 1) * (s**20 + (1 - s) ** 20)
    p = np.zeros_like(h)
    c = Params(
        arithmetic=arithmetic,
        A=b.A,
        precursor=0.05,
        pin=b.men,
        closed=True,
        tolerance=2e-9,
    )
    t = 0.0
    x = b.nodes(grid.X, t)
    rows = []
    snaps = {}
    mass0 = grid.mass(grid.areas(x), False).diagonal() @ h
    loss = 0.0
    size = b.dt
    end = 0.0
    for phase, duration in [
        ("closure", b.down),
        ("pause", b.pause),
        ("opening", b.up),
        ("hold", b.hold),
    ]:
        end += duration
        while t < end:
            start = perf_counter()
            stats = []
            for retry in range(c.halvings + 1):
                target = min(t + size, end)
                if end - target < 1e-12:
                    target = end
                if target - t < 1e-10:
                    raise NewtonFailure(f"underflow t={t}, min={h.min()}")
                new = b.nodes(grid.X, target)
                g = Geometry(grid, x, new, target - t)
                # Delete the exterior swept flux: the physical flux balances it.
                g.adv = g.adv - diags(g.boundary)
                g.lids = (s == 0) | (s == 1)
                J = (
                    b.E
                    + b.spot
                    * np.exp(-np.sum((new - b.x0) ** 2, axis=1) / (2 * b.sigma**2))
                    if phase == "hold"
                    else np.zeros_like(h)
                )
                if exchange and phase != "hold":
                    # Prescribed thickness times signed area swept at each lid.
                    J = exchange * g.boundary / (g.dt * g.M.diagonal())
                try:
                    u, v, it = step(h, p, g, c, -J, stats, compute_cond)
                    break
                except NewtonFailure:
                    if retry == c.halvings:
                        raise
                    size = g.dt / 2
            elapsed = perf_counter() - start
            kappa = None
            if checkpoints and target == end:
                _, jac = system(u, v, h, g, c, -J)
                A, _, _ = ruiz(jac)
                kappa = condition(A, splu(A))
            if target == end or t < end - duration / 2 <= target:
                snaps[phase + ("" if target == end else "_mid")] = (
                    new,
                    u,
                    grid.tri,
                    target,
                )
            h, p, t, x = u, v, target, new
            weights = g.M.diagonal()
            loss += g.dt * (weights @ J)
            mass = weights @ h
            k = g.raw_k
            rows.append(
                dict(
                    phase=phase,
                    t=t,
                    dt=g.dt,
                    aperture=b.aperture(t),
                    seconds=elapsed,
                    retries=retry,
                    iterations=it,
                    condition=kappa,
                    raw=max((r for r, _ in stats if r is not None), default=None),
                    scaled=max((r for _, r in stats if r is not None), default=None),
                    area=g.area.min(),
                    kmin=k[grid.interior].min(),
                    kmin_all=k.min(),
                    negative_fraction=(k < 0).mean(),
                    gcl=g.gcl,
                    mass0=mass0,
                    mass=mass,
                    **({"net_export": loss} if exchange else {"evaporated": loss}),
                    relative_balance=abs(mass + loss - mass0) / mass0,
                    residual=abs(mass + loss - mass0),
                    minimum=h.min(),
                    pin_error=max(abs(h[g.lids] - b.men)),
                    **troughs(h, b),
                )
            )
            size = min(b.dt, size * 1.3)
    return rows, snaps


def metrics(rows):
    """All balance errors include the initial state and cumulative evaporation."""
    open_rows = [r for r in rows if r["phase"] in ("opening", "hold")]
    hold = [r for r in rows if r["phase"] == "hold"]

    def line(r):
        return (
            max(r["lower"], r["upper"])
            if None not in (r["lower"], r["upper"])
            else np.inf
        )

    black = min(open_rows, key=line)
    visible = any(
        line(r) < 0.8 * r["center"]
        and min(r["lower_coverage"], r["upper_coverage"]) >= 0.5
        for r in hold
    )
    focus = min(hold, key=lambda r: r["center"])
    return dict(
        steps=len(rows),
        end=rows[-1]["t"],
        min_aperture=min(r["aperture"] for r in rows),
        mass0=rows[0]["mass0"],
        mass_end=rows[-1]["mass"],
        evaporated=rows[-1]["evaporated"],
        max_balance=max(r["residual"] for r in rows),
        max_relative_balance=max(r["relative_balance"] for r in rows),
        min_h=min(r["minimum"] for r in rows),
        max_pin_error=max(r["pin_error"] for r in rows),
        upper=black["upper"],
        lower=black["lower"],
        black_line=line(black),
        black_time=black["t"],
        black_center=black["center"],
        visible=bool(visible),
        focal=focus["center"],
        focal_time=focus["t"],
        center_is_min=bool(abs(focus["minimum"] - focus["center"]) < 1e-12),
        first_center_le_precursor=next(
            (r["t"] for r in hold if r["center"] <= 0.05), None
        ),
        area_min=min(r["area"] for r in rows),
        interior_k_min=min(r["kmin"] for r in rows),
        all_k_min=min(r["kmin_all"] for r in rows),
        max_negative_fraction=max(r["negative_fraction"] for r in rows),
        max_gcl=max(r["gcl"] for r in rows),
        dt_min=min(r["dt"] for r in rows),
        dt_max=max(r["dt"] for r in rows),
        halvings=sum(r["retries"] for r in rows),
        max_iterations=max(r["iterations"] for r in rows),
        mean_iterations=np.mean([r["iterations"] for r in rows]),
        checkpoint_conditions={
            r["phase"]: r["condition"] for r in rows if r["condition"] is not None
        },
        seconds_per_step=np.mean([r["seconds"] for r in rows]),
        # Exhausted retries and singular factorizations abort the cycle.
        unrecovered=0,
        singular=0,
    )
