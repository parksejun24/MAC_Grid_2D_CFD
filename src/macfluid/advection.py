from __future__ import annotations

import numpy as np

from .boundaries import apply_boundaries
from .config import SimConfig
from .grid import cell_center_xy, u_face_center_xy, v_face_center_xy
from .sampling import sample_scalar, sample_u, sample_v, sample_velocity
from .state import FluidState


def _clamp_world(config: SimConfig, x: float, y: float) -> tuple[float, float]:
    return (
        float(np.clip(x, 0.0, config.width)),
        float(np.clip(y, 0.0, config.height)),
    )


def advect_dye(state: FluidState, config: SimConfig, dt: float) -> None:
    old_dye = state.dye.copy()
    old_u = state.u.copy()
    old_v = state.v.copy()
    for j in range(config.ny):
        for i in range(config.nx):
            x, y = cell_center_xy(config, i, j)
            velocity = sample_velocity(old_u, old_v, x, y, config)
            prev_x, prev_y = _clamp_world(config, x - dt * velocity[0], y - dt * velocity[1])
            state.dye_next[j, i] = sample_scalar(old_dye, prev_x, prev_y, config)
    state.dye[:, :] = np.maximum(state.dye_next, 0.0)


def advect_velocity(state: FluidState, config: SimConfig, dt: float) -> None:
    old_u = state.u.copy()
    old_v = state.v.copy()
    for j in range(config.ny):
        for i in range(config.nx + 1):
            x, y = u_face_center_xy(config, i, j)
            velocity = sample_velocity(old_u, old_v, x, y, config)
            prev_x, prev_y = _clamp_world(config, x - dt * velocity[0], y - dt * velocity[1])
            state.u_next[j, i] = sample_u(old_u, prev_x, prev_y, config)
    for j in range(config.ny + 1):
        for i in range(config.nx):
            x, y = v_face_center_xy(config, i, j)
            velocity = sample_velocity(old_u, old_v, x, y, config)
            prev_x, prev_y = _clamp_world(config, x - dt * velocity[0], y - dt * velocity[1])
            state.v_next[j, i] = sample_v(old_v, prev_x, prev_y, config)
    state.u[:, :] = state.u_next
    state.v[:, :] = state.v_next
    apply_boundaries(state, config)
