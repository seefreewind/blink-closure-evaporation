"""Dimensionless closed-film blink experiments."""

from dataclasses import dataclass

import numpy as np

from .diagnostics import black_line, measures
from .linalg import linear_step
from .marangoni import coupled
from .mesh1d import Mesh, weights
from .params import Params
from .solver1d import NewtonFailure


@dataclass(frozen=True)
class Blink:
    L0: float = 5.0
    fraction: float = 0.05
    down: float = 0.15
    pause: float = 0.03
    up: float = 0.7
    hold: float = 0.4
    men: float | None = 2.0
    scaled: bool = True
    n: int = 32
    E: float = 0.02
    Ma: float = 0.5
    Pe: float = 1.0
    A: float = 1.0
    dt: float = 0.015

    def length(self, t):
        phase = np.clip(t / self.down, 0.0, 1.0) - np.clip(
            (t - self.down - self.pause) / self.up, 0.0, 1.0
        )
        return self.L0 * (1 - (1 - self.fraction) * (0.5 - 0.5 * np.cos(np.pi * phase)))

    def initial(self):
        s = np.linspace(0, 1, self.n + 1)
        h = np.ones_like(s)
        if self.men is not None:
            h += (self.men - 1) * (s**24 + (1 - s) ** 24)
        return h, np.zeros_like(h), 1 + 0.1 * np.cos(2 * np.pi * s)


def advance(state, g, params, b, stats):
    h, p, c = state
    args = h, c, g, params, b.E, b.Ma, b.Pe
    y = np.concatenate(state)
    for i in range(params.iterations + 1):
        r, J = coupled(y, *args)
        norm = np.linalg.norm(r)
        delta, k, ks = linear_step(J, r, b.scaled, blink=True)
        if not np.isfinite(k):
            raise ArithmeticError("nonfinite condition estimate")
        stats.append((k, ks))
        if (
            norm < params.tolerance
            and max(abs(x.sum()) for x in np.split(r, 3)[::2]) < 1e-12
        ):
            return np.split(y, 3), i, norm
        alpha = 1.0
        for u, v in zip(np.split(y, 3)[::2], np.split(delta, 3)[::2], strict=True):
            if v.min() < 0:
                m = v < 0
                alpha = min(alpha, 0.99 * np.min(-u[m] / v[m]))
        while alpha > 1e-10:
            trial = y + alpha * delta
            if (
                np.linalg.norm(coupled(trial, *args, jac=False))
                <= (1 - params.armijo * alpha) * norm
            ):
                y = trial
                break
            alpha *= 0.5
        else:
            if (
                b.scaled
                and norm < 10 * params.tolerance
                and np.max(abs(delta)) < 1e-9
                and max(abs(x.sum()) for x in np.split(r, 3)[::2]) < 1e-12
            ):
                return np.split(y, 3), i, norm
            break
    raise NewtonFailure(f"residual {norm:g}, iteration {i}")


def cycle(b, verbose=False, rejections=None):
    params = Params(A=b.A, precursor=0.05, pin=b.men, closed=True, tolerance=5e-8)
    state = b.initial()
    rows = []
    profiles = []
    t = 0.0
    size = b.dt

    def record(phase, dt, it, retries, k, res):
        h, p, c = state
        L = b.length(t)
        rows.append(
            dict(
                t=t,
                L=L,
                phase=phase,
                dt=dt,
                iterations=it,
                retries=retries,
                kmin=min((x[0] for x in k), default=None),
                kmax=max((x[0] for x in k), default=None),
                scaled_max=max((x[1] for x in k if x[1] is not None), default=None),
                residual=res,
                cmin=c.min(),
                cmass=weights(b.n, L) @ c,
                **measures(h, L, params),
                **black_line(h, L),
            )
        )
        profiles.append(np.array(state))

    record("initial", 0, 0, 0, [], 0)
    end = 0.0
    for phase, duration in [
        ("closure", b.down),
        ("pause", b.pause),
        ("opening", b.up),
        ("hold", b.hold),
    ]:
        end += duration
        while t < end:
            stats = []
            for retry in range(params.halvings + 1):
                target = min(end, t + size)
                if end - target < 1e-13:
                    target = end
                if target - t < 1e-9:
                    raise NewtonFailure(
                        f"underflow {t}, {min(state[0])}, {min(state[2])}"
                    )
                g = Mesh(b.n, b.length(t), b.length(target), target - t)
                try:
                    state, it, res = advance(state, g, params, b, stats)
                    break
                except NewtonFailure as err:
                    if rejections is not None:
                        rejections.append(
                            dict(
                                t=t,
                                attempt_dt=g.dt,
                                reason=str(err),
                                kmax=max(x[0] for x in stats),
                            )
                        )
                    if verbose:
                        print(t, g.dt, err, flush=True)
                    if retry == params.halvings:
                        raise
                    size = g.dt / 2
            t = target
            record(phase, g.dt, it, retry, stats, res)
            size = min(b.dt, size * 1.3)
        if verbose:
            print(rows[-1], flush=True)
    return rows, np.array(profiles)


def closed_case():
    return Blink(L0=3.0, up=1.0, fraction=0.1, men=None, A=0, E=0, Ma=0)


def energy_case():
    """Delta E + ||grad delta h||²/2 + dt * integral(m |grad p|²) = 0.

    Test the closed fixed-grid mass equation by p and the pressure
    equation by delta h. The lumped secant gives the exact potential
    difference and polarization gives the first two gradient terms.
    """
    from .mobility import mobility
    from .solver1d import evolve

    c = Params(A=8.0, precursor=0.05, closed=True, tolerance=1e-13)
    s = np.linspace(0, 1, 65)
    old = 0.1 + 0.04 * (1 + np.cos(2 * np.pi * s))
    rows = [
        dict(t=0.0, dt=0.0, iterations=0, retries=0, balance=0.0, **measures(old, 1, c))
    ]
    for t, h, p, g, it, retry in evolve(old, lambda t: 1.0, 0.1, 0.002, c):
        v = measures(h, 1, c)
        m = mobility(h[:-1], h[1:])[0]
        defect = (
            v["energy"]
            - rows[-1]["energy"]
            + (0.5 * np.sum(np.diff(h - old) ** 2) + g.dt * (m @ np.diff(p) ** 2))
            / g.dx
        )
        rows.append(
            dict(t=t, dt=g.dt, iterations=it, retries=retry, balance=defect, **v)
        )
        old = h
    return rows
