from __future__ import annotations

import numpy as np

from .advection import advect_dye, advect_velocity
from .boundaries import apply_boundaries
from .config import SimConfig
from .interaction import MouseInput, apply_mouse_force, inject_mouse_dye
from .operators import compute_divergence
from .pressure import project
from .state import FluidState


def step(
    state: FluidState,
    config: SimConfig,
    dt: float,
    mouse_input: MouseInput | None = None,
) -> dict[str, float]:
    pre_projection_divergence = 0.0
    if mouse_input is not None and mouse_input.pressed:
        apply_mouse_force(
            state,
            config,
            mouse_input.position,
            mouse_input.velocity,
            config.mouse_radius,
            config.mouse_strength,
            dt,
        )
    apply_boundaries(state, config)
    advect_velocity(state, config, dt)
    apply_boundaries(state, config)
    state.divergence[:, :] = compute_divergence(state.u, state.v, config)
    pre_projection_divergence = float(np.max(np.abs(state.divergence)))
    before, after = project(state, config, dt)
    advect_dye(state, config, dt)
    if mouse_input is not None and mouse_input.pressed:
        inject_mouse_dye(
            state,
            config,
            mouse_input.position,
            mouse_input.color if mouse_input.color is not None else np.array([0.1, 0.7, 1.0]),
            config.dye_radius,
            config.dye_rate,
            dt,
        )
    state.dye *= float(np.exp(-config.dye_decay * dt))
    return {
        "pre_projection_divergence": pre_projection_divergence,
        "projection_before": before,
        "projection_after": after,
    }
