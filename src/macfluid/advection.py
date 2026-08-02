from __future__ import annotations

import numpy as np

from .boundaries import apply_boundaries
from .config import SimConfig
from .grid import cell_center_xy, u_face_center_xy, v_face_center_xy
from .sampling import sample_scalar, sample_u, sample_v, sample_velocity
from .state import FluidState


def _clamp_world(config: SimConfig, x: float, y: float) -> tuple[float, float]:
    """역추적한 위치가 시뮬레이션 영역 밖으로 나가지 않게 제한한다."""
    return (
        float(np.clip(x, 0.0, config.width)),
        float(np.clip(y, 0.0, config.height)),
    )


def advect_dye(state: FluidState, config: SimConfig, dt: float) -> None:
    """Semi-Lagrangian 방식으로 염료를 속도장에 따라 이동시킨다.

    각 현재 셀 중심에서 속도를 샘플링한 뒤, `x_prev = x - dt * velocity`로
    한 스텝 전 위치를 역추적한다. 새 염료값은 그 이전 위치에 있던 염료값을
    보간해서 가져온다.
    """
    # old_* 복사본을 사용해야 이번 루프에서 갱신한 새 값이 다른 셀 계산에 섞이지 않는다.
    old_dye = state.dye.copy()
    old_u = state.u.copy()
    old_v = state.v.copy()
    for j in range(config.ny):
        for i in range(config.nx):
            # 염료는 셀 중심에 있으므로 현재 셀 중심의 물리 좌표에서 계산한다.
            x, y = cell_center_xy(config, i, j)
            velocity = sample_velocity(old_u, old_v, x, y, config)

            # 현재 위치로 도착한 유체 입자가 이전 시각에 있었을 위치를 찾는다.
            prev_x, prev_y = _clamp_world(config, x - dt * velocity[0], y - dt * velocity[1])
            state.dye_next[j, i] = sample_scalar(old_dye, prev_x, prev_y, config)

    # 음수 염료 농도는 물리적으로 의미가 없으므로 0 이상으로 제한한다.
    state.dye[:, :] = np.maximum(state.dye_next, 0.0)


def advect_velocity(state: FluidState, config: SimConfig, dt: float) -> None:
    """Semi-Lagrangian 방식으로 속도장 자체를 이류시킨다.

    속도도 유체와 함께 운반되는 물리량이다. u와 v는 서로 다른 MAC 면 위치에
    저장되어 있으므로 각 성분의 저장 위치에서 따로 역추적하고 샘플링한다.
    """
    old_u = state.u.copy()
    old_v = state.v.copy()

    # u 성분은 세로 면 중심에서 정의된다. 각 u 면마다 이전 위치의 u 값을 가져온다.
    for j in range(config.ny):
        for i in range(config.nx + 1):
            x, y = u_face_center_xy(config, i, j)
            velocity = sample_velocity(old_u, old_v, x, y, config)
            prev_x, prev_y = _clamp_world(config, x - dt * velocity[0], y - dt * velocity[1])
            state.u_next[j, i] = sample_u(old_u, prev_x, prev_y, config)

    # v 성분은 가로 면 중심에서 정의된다. 각 v 면마다 이전 위치의 v 값을 가져온다.
    for j in range(config.ny + 1):
        for i in range(config.nx):
            x, y = v_face_center_xy(config, i, j)
            velocity = sample_velocity(old_u, old_v, x, y, config)
            prev_x, prev_y = _clamp_world(config, x - dt * velocity[0], y - dt * velocity[1])
            state.v_next[j, i] = sample_v(old_v, prev_x, prev_y, config)

    # next 버퍼에 완성된 새 속도장을 현재 상태로 복사한다.
    state.u[:, :] = state.u_next
    state.v[:, :] = state.v_next

    # 이류 보간 때문에 벽 속도가 조금 생길 수 있으므로 마지막에 경계조건을 다시 적용한다.
    apply_boundaries(state, config)
