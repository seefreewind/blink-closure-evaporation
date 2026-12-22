"""Curved lids with finite, blunt canthal ends and a fixed mesh topology."""

from dataclasses import dataclass

import numpy as np

from .mesh2d import Grid


@dataclass(frozen=True)
class Eye:
    nx: int = 24
    ny: int = 16
    width: float = 18.0
    height: float = 8.0
    corner: float = 0.65
    gap: float = 0.1
    down: float = 0.12
    pause: float = 0.03
    up: float = 1.2
    hold: float = 0.20
    dt: float = 0.015
    E: float = 0.02
    spot: float = 0.0
    sigma: float = 1.4
    x0: tuple[float, float] = (0.0, 0.0)
    men: float = 2.0
    A: float = 1.0

    def aperture(self, t):
        phase = np.clip(t / self.down, 0, 1) - np.clip(
            (t - self.down - self.pause) / self.up, 0, 1
        )
        return 1 - (1 - self.gap) * (0.5 - 0.5 * np.cos(np.pi * phase))

    def grid(self):
        # Shorter diagonal for each trapezoid, independent of vertical scaling.
        i, j = np.meshgrid(np.arange(self.nx) + 0.5, np.arange(self.ny) + 0.5)
        return Grid(self.nx, self.ny, flip=(i - self.nx / 2) * (j - self.ny / 2) < 0)

    def nodes(self, X, t):
        x = (X[:, 0] - 0.5) * self.width
        H = self.height * (1 - (1 - self.corner) * (2 * x / self.width) ** 2)
        return np.c_[x, (X[:, 1] - 0.5) * H * self.aperture(t)]


def cases():
    from dataclasses import replace

    uniform = Eye()
    focal = replace(uniform, spot=7.15)
    return dict(
        closed=replace(uniform, E=0.0),
        uniform=uniform,
        focal=focal,
        fine=replace(focal, nx=48, ny=32),
    )
