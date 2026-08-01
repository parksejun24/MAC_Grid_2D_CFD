from __future__ import annotations

import numpy as np

from .boundaries import apply_boundaries
from .config import SimConfig
from .operators import compute_divergence
from .state import FluidState


def _apply_pressure_neumann(p: np.ndarray) -> None:
    p[:, 0] = p[:, 1]
    p[:, -1] = p[:, -2]
    p[0, :] = p[1, :]
    p[-1, :] = p[-2, :]


def solve_pressure_jacobi(
    pressure: np.ndarray,
    divergence: np.ndarray,
    config: SimConfig,
    dt: float,
    iterations: int | None = None,
) -> None:
    count = config.pressure_iterations if iterations is None else iterations
    p_old = np.zeros_like(pressure)
    p_new = np.zeros_like(pressure)
    rhs = config.rho / dt * divergence
    h2 = config.h * config.h

    for _ in range(count):
        p_new[1:-1, 1:-1] = 0.25 * (
            p_old[1:-1, 2:]
            + p_old[1:-1, :-2]
            + p_old[2:, 1:-1]
            + p_old[:-2, 1:-1]
            - h2 * rhs[1:-1, 1:-1]
        )
        _apply_pressure_neumann(p_new)
        p_old, p_new = p_new, p_old

    pressure[:, :] = p_old
    pressure -= float(np.mean(pressure))


def subtract_pressure_gradient(
    u: np.ndarray,
    v: np.ndarray,
    pressure: np.ndarray,
    config: SimConfig,
    dt: float,
) -> None:
    u[:, 1:-1] -= dt / config.rho * (pressure[:, 1:] - pressure[:, :-1]) / config.dx
    v[1:-1, :] -= dt / config.rho * (pressure[1:, :] - pressure[:-1, :]) / config.dy


def project(state: FluidState, config: SimConfig, dt: float) -> tuple[float, float]:
    apply_boundaries(state, config)
    state.divergence[:, :] = compute_divergence(state.u, state.v, config)
    before = float(np.max(np.abs(state.divergence)))
    solve_pressure_jacobi(state.pressure, state.divergence, config, dt)
    subtract_pressure_gradient(state.u, state.v, state.pressure, config, dt)
    apply_boundaries(state, config)
    state.divergence[:, :] = compute_divergence(state.u, state.v, config)
    after = float(np.max(np.abs(state.divergence)))
    return before, after
