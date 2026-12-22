from dataclasses import dataclass

import numpy as np


def weights(n, L):
    v = np.full(n + 1, L / n)
    v[[0, -1]] *= 0.5
    return v


@dataclass
class Mesh:
    n: int
    old: float
    new: float
    dt: float

    def __post_init__(self):
        if min(self.n, self.old, self.new, self.dt) <= 0:
            raise ValueError("positive mesh size, lengths and time step required")
        self.s = np.linspace(0, 1, self.n + 1)
        self.mid = (self.old + self.new) / 2
        self.x = self.mid * self.s
        self.w = self.x / self.mid * ((self.new - self.old) / self.dt)
        self.speed = (self.w[:-1] + self.w[1:]) / 2
        self.dx = self.new / self.n
        self.mass = weights(self.n, self.new)
        self.swept = weights(self.n, self.new - self.old)
