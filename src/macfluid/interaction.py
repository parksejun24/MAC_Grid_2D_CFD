from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .boundaries import apply_boundaries
from .config import SimConfig
from .grid import cell_center_xy, u_face_center_xy, v_face_center_xy
from .state import FluidState


@dataclass(frozen=True)
class MouseInput:
    pressed: bool
    position: np.ndarray
    velocity: np.ndarray
    color: np.ndarray | None = None


def _clamped_mouse_velocity(config: SimConfig, mouse_velocity: np.ndarray) -> np.ndarray:
    velocity = np.asarray(mouse_velocity, dtype=np.float64)
    speed = float(np.linalg.norm(velocity))
    if speed > config.max_force_speed:
        velocity = velocity * (config.max_force_speed / speed)
    return velocity


def _weight(distance_sq: float, radius: float) -> float:
    return float(np.exp(-distance_sq / (2.0 * radius * radius)))


def apply_mouse_force(
    state: FluidState,
    config: SimConfig,
    mouse_pos: np.ndarray,
    mouse_velocity: np.ndarray,
    radius: float,
    strength: float,
    dt: float,
) -> None:
    pos = np.asarray(mouse_pos, dtype=np.float64)
    velocity = _clamped_mouse_velocity(config, mouse_velocity)
    cutoff_sq = (3.0 * radius) ** 2
    for j in range(config.ny):
        for i in range(config.nx + 1):
            x, y = u_face_center_xy(config, i, j)
            dist_sq = (x - pos[0]) ** 2 + (y - pos[1]) ** 2
            if dist_sq <= cutoff_sq:
                state.u[j, i] += strength * velocity[0] * _weight(dist_sq, radius) * dt
    for j in range(config.ny + 1):
        for i in range(config.nx):
            x, y = v_face_center_xy(config, i, j)
            dist_sq = (x - pos[0]) ** 2 + (y - pos[1]) ** 2
            if dist_sq <= cutoff_sq:
                state.v[j, i] += strength * velocity[1] * _weight(dist_sq, radius) * dt
    apply_boundaries(state, config)


def inject_mouse_dye(
    state: FluidState,
    config: SimConfig,
    mouse_pos: np.ndarray,
    color: np.ndarray,
    radius: float,
    rate: float,
    dt: float,
) -> None:
    pos = np.asarray(mouse_pos, dtype=np.float64)
    rgb = np.asarray(color, dtype=np.float64)
    if rgb.shape != (3,):
        raise ValueError("color must have shape (3,)")
    cutoff_sq = (3.0 * radius) ** 2
    i_min = max(0, int(np.floor((pos[0] - 3.0 * radius) / config.dx - 0.5)))
    i_max = min(config.nx - 1, int(np.ceil((pos[0] + 3.0 * radius) / config.dx - 0.5)))
    j_min = max(0, int(np.floor((pos[1] - 3.0 * radius) / config.dy - 0.5)))
    j_max = min(config.ny - 1, int(np.ceil((pos[1] + 3.0 * radius) / config.dy - 0.5)))
    for j in range(j_min, j_max + 1):
        for i in range(i_min, i_max + 1):
            x, y = cell_center_xy(config, i, j)
            dist_sq = (x - pos[0]) ** 2 + (y - pos[1]) ** 2
            if dist_sq <= cutoff_sq:
                state.dye[j, i] += rate * rgb * _weight(dist_sq, radius) * dt
    np.clip(state.dye, 0.0, config.max_dye_value, out=state.dye)
