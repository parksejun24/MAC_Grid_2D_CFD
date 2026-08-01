from __future__ import annotations

import numpy as np

from .config import SimConfig


def bilinear_sample_grid(field: np.ndarray, gx: float, gy: float) -> np.ndarray:
    ny, nx = field.shape[:2]
    gx = float(np.clip(gx, 0.0, max(nx - 1.0, 0.0)))
    gy = float(np.clip(gy, 0.0, max(ny - 1.0, 0.0)))
    i0 = int(np.floor(gx))
    j0 = int(np.floor(gy))
    i1 = min(i0 + 1, nx - 1)
    j1 = min(j0 + 1, ny - 1)
    tx = gx - i0
    ty = gy - j0
    a = field[j0, i0]
    b = field[j0, i1]
    c = field[j1, i0]
    d = field[j1, i1]
    return (
        (1.0 - tx) * (1.0 - ty) * a
        + tx * (1.0 - ty) * b
        + (1.0 - tx) * ty * c
        + tx * ty * d
    )


def sample_scalar(field: np.ndarray, x: float, y: float, config: SimConfig) -> np.ndarray:
    gx = x / config.dx - 0.5
    gy = y / config.dy - 0.5
    return bilinear_sample_grid(field, gx, gy)


def sample_u(u: np.ndarray, x: float, y: float, config: SimConfig) -> float:
    gx = x / config.dx
    gy = y / config.dy - 0.5
    return float(bilinear_sample_grid(u, gx, gy))


def sample_v(v: np.ndarray, x: float, y: float, config: SimConfig) -> float:
    gx = x / config.dx - 0.5
    gy = y / config.dy
    return float(bilinear_sample_grid(v, gx, gy))


def sample_velocity(
    u: np.ndarray,
    v: np.ndarray,
    x: float,
    y: float,
    config: SimConfig,
) -> np.ndarray:
    return np.array([sample_u(u, x, y, config), sample_v(v, x, y, config)])
