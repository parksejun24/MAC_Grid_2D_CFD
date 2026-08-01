from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import SimConfig


@dataclass
class FluidState:
    pressure: np.ndarray
    divergence: np.ndarray
    dye: np.ndarray
    u: np.ndarray
    v: np.ndarray
    dye_next: np.ndarray
    u_next: np.ndarray
    v_next: np.ndarray

    def validate(self, config: SimConfig) -> None:
        shapes = {
            "pressure": (config.ny, config.nx),
            "divergence": (config.ny, config.nx),
            "dye": (config.ny, config.nx, 3),
            "u": (config.ny, config.nx + 1),
            "v": (config.ny + 1, config.nx),
            "dye_next": (config.ny, config.nx, 3),
            "u_next": (config.ny, config.nx + 1),
            "v_next": (config.ny + 1, config.nx),
        }
        for name, expected in shapes.items():
            actual = getattr(self, name).shape
            if actual != expected:
                raise ValueError(f"{name} shape {actual} != {expected}")


def make_state(config: SimConfig) -> FluidState:
    pressure = np.zeros((config.ny, config.nx), dtype=np.float64)
    divergence = np.zeros_like(pressure)
    dye = np.zeros((config.ny, config.nx, 3), dtype=np.float64)
    u = np.zeros((config.ny, config.nx + 1), dtype=np.float64)
    v = np.zeros((config.ny + 1, config.nx), dtype=np.float64)
    return FluidState(
        pressure=pressure,
        divergence=divergence,
        dye=dye,
        u=u,
        v=v,
        dye_next=np.zeros_like(dye),
        u_next=np.zeros_like(u),
        v_next=np.zeros_like(v),
    )
