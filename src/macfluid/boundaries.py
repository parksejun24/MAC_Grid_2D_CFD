from __future__ import annotations

import numpy as np

from .config import SimConfig
from .state import FluidState


def apply_boundaries(
    state_or_u: FluidState | np.ndarray,
    config: SimConfig | None = None,
    v: np.ndarray | None = None,
) -> None:
    """닫힌 박스 경계조건을 적용한다.

    벽을 통과하는 법선 방향 속도만 0으로 만든다.
    왼쪽/오른쪽 벽에서는 x 방향 속도 `u`가 법선 성분이고,
    아래/위 벽에서는 y 방향 속도 `v`가 법선 성분이다.
    """
    # 테스트 편의를 위해 FluidState 전체 또는 u/v 배열 쌍을 모두 받을 수 있게 했다.
    if isinstance(state_or_u, FluidState):
        u_arr = state_or_u.u
        v_arr = state_or_u.v
    else:
        if v is None:
            raise ValueError("v is required when applying boundaries to raw arrays")
        u_arr = state_or_u
        v_arr = v

    # u[:, 0]과 u[:, -1]은 각각 왼쪽/오른쪽 벽의 세로 면 속도다.
    u_arr[:, 0] = 0.0
    u_arr[:, -1] = 0.0

    # v[0, :]와 v[-1, :]은 각각 아래/위 벽의 가로 면 속도다.
    v_arr[0, :] = 0.0
    v_arr[-1, :] = 0.0
