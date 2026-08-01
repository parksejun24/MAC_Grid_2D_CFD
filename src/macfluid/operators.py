from __future__ import annotations

import numpy as np

from .config import SimConfig


def compute_divergence(u: np.ndarray, v: np.ndarray, config: SimConfig) -> np.ndarray:
    return (u[:, 1:] - u[:, :-1]) / config.dx + (v[1:, :] - v[:-1, :]) / config.dy


def cell_centered_velocity(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uc = 0.5 * (u[:, 1:] + u[:, :-1])
    vc = 0.5 * (v[1:, :] + v[:-1, :])
    return uc, vc
