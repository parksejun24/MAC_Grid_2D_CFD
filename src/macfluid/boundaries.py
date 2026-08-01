from __future__ import annotations

import numpy as np

from .config import SimConfig
from .state import FluidState


def apply_boundaries(
    state_or_u: FluidState | np.ndarray,
    config: SimConfig | None = None,
    v: np.ndarray | None = None,
) -> None:
    if isinstance(state_or_u, FluidState):
        u_arr = state_or_u.u
        v_arr = state_or_u.v
    else:
        if v is None:
            raise ValueError("v is required when applying boundaries to raw arrays")
        u_arr = state_or_u
        v_arr = v
    u_arr[:, 0] = 0.0
    u_arr[:, -1] = 0.0
    v_arr[0, :] = 0.0
    v_arr[-1, :] = 0.0
