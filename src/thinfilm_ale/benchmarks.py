import numpy as np

from .diagnostics import gcl, measures
from .params import Params
from .solver1d import evolve


def free_stream():
    def length(t):
        return 1 - 0.6 * np.sin(np.pi * t)

    rows = []
    swept = 0.0
    c = Params()
    for t, h, _p, g, _it, retry in evolve(np.ones(65), length, 1.0, 0.005, c):
        swept += g.dt * g.w[-1] * h[-1]
        v = measures(h, g.new, c)
        rows.append(
            dict(
                t=t,
                L=g.new,
                **v,
                error=max(abs(h - 1)),
                gcl=gcl(g),
                drift=abs(v["mass"] - 1),
                balance=abs(v["mass"] - 1 - swept),
                retries=retry,
            )
        )
    return rows


def length(t):
    return 1 + 0.3 * np.sin(2 * np.pi * t)


def exact(s, t):
    return 1 + 0.3 * np.cos(2 * np.pi * s) * np.exp(-0.5 * t)


def forcing(s, t):
    k = 2 * np.pi / length(t)
    h = exact(s, t)
    hx = -0.3 * k * np.sin(2 * np.pi * s) * np.exp(-0.5 * t)
    return (
        -0.5 * (h - 1)
        - s * 0.6 * np.pi * np.cos(2 * np.pi * t) * hx
        - 3 * h**2 * k**2 * hx**2
        + h**3 * k**4 * (h - 1)
    )


def mms(n, dt=5e-5, end=0.005):
    s = np.linspace(0, 1, n + 1)
    retries = 0
    updates = 0
    for state in evolve(exact(s, 0), length, end, dt, source=forcing):
        t, h, _p, g, it, retry = state
        retries += retry
        updates += it
    z, w = np.polynomial.legendre.leggauss(6)
    a = (1 + z) / 2
    error = h[:-1, None] + np.diff(h)[:, None] * a - exact(s[:-1, None] + a / n, t)
    return dict(
        N=n,
        dt=dt,
        t=t,
        L2=np.sqrt(g.dx / 2 * np.sum(w * error**2)),
        retries=retries,
        updates=updates,
    )


def stress(baseline=False, energy=False, sign=-1):
    c = Params(baseline=baseline, pressure_sign=sign)
    s = np.linspace(0, 1, 65)
    h = 0.05 + 0.15 * (1 - np.exp(-(((s - 0.5) / 0.12) ** 2)))

    def domain(t):
        return 1.0 if energy else 1 - 0.02 * np.sin(np.pi * t / 3.2e-6)

    def source(s, t):
        return 0.0 if energy else -34500 * np.exp(-(((s - 0.5) / 0.008) ** 2))

    rows = [dict(t=0.0, L=1.0, **measures(h, 1.0, c), iterations=0, retries=0)]
    initial = h
    for t, h, _p, g, it, retry in evolve(initial, domain, 1.6e-6, 1e-7, c, source):
        rows.append(
            dict(t=t, L=g.new, **measures(h, g.new, c), iterations=it, retries=retry)
        )
    return rows
