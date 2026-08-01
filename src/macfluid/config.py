from __future__ import annotations

from dataclasses import dataclass
from math import isclose


@dataclass(frozen=True)
class SimConfig:
    nx: int = 128
    ny: int = 128
    width: float = 1.0
    height: float = 1.0
    rho: float = 1.0
    dt: float = 1.0 / 60.0
    pressure_iterations: int = 160
    dye_decay: float = 0.12
    mouse_radius: float = 0.06
    dye_radius: float = 0.035
    mouse_strength: float = 8.0
    dye_rate: float = 3.0
    max_force_speed: float = 30.0
    max_dye_value: float = 20.0

    def __post_init__(self) -> None:
        if self.nx < 4 or self.ny < 4:
            raise ValueError("nx and ny must be at least 4")
        if self.width <= 0.0 or self.height <= 0.0:
            raise ValueError("domain dimensions must be positive")
        if self.rho <= 0.0 or self.dt <= 0.0:
            raise ValueError("rho and dt must be positive")
        if not isclose(self.dx, self.dy, rel_tol=0.0, abs_tol=1e-14):
            raise ValueError("v1 requires square cells: dx must equal dy")

    @property
    def dx(self) -> float:
        return self.width / self.nx

    @property
    def dy(self) -> float:
        return self.height / self.ny

    @property
    def h(self) -> float:
        return self.dx
