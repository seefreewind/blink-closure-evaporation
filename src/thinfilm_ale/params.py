from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    A: float = 0.0
    precursor: float = 0.02
    baseline: bool = False
    pressure_sign: int = -1
    tolerance: float = 2e-11
    iterations: int = 25
    halvings: int = 12
    armijo: float = 1e-4
    closed: bool = False
    pin: float | None = None

    # Optional ablation overrides. The historical baseline selects all three.
    consistent_mass: bool | None = None
    arithmetic: bool | None = None
    clip: bool | None = None

    @property
    def consistent(self):
        return self.baseline if self.consistent_mass is None else self.consistent_mass

    @property
    def use_arithmetic(self):
        return self.baseline if self.arithmetic is None else self.arithmetic

    @property
    def protected(self):
        return not self.baseline if self.clip is None else self.clip
