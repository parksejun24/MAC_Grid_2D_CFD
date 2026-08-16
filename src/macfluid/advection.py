from __future__ import annotations

import numpy as np

from .boundaries import apply_boundaries
from .config import SimConfig
from .sampling import sample_scalar_many, sample_u_many, sample_v_many, sample_velocity_many
from .state import FluidState


def _clamp_world_positions(values: np.ndarray, upper: float) -> np.ndarray:
    """역추적한 물리 좌표가 시뮬레이션 영역 밖으로 나가지 않게 제한한다.

    이 프로젝트는 우선 비압축성 MAC solver 검증을 목표로 하므로, 벽에서 튕기는
    시각 효과보다 닫힌 용기의 no-penetration 조건을 일관되게 유지한다.
    """
    return np.clip(values, 0.0, upper)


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

    # 염료는 셀 중심에 있으므로 모든 셀 중심의 물리 좌표장을 만든다.
    xs = (np.arange(config.nx, dtype=np.float64) + 0.5) * config.dx
    ys = (np.arange(config.ny, dtype=np.float64) + 0.5) * config.dy
    x, y = np.meshgrid(xs, ys)

    # 각 현재 셀 중심에서 속도장을 샘플링한다.
    velocity_u, velocity_v = sample_velocity_many(old_u, old_v, x, y, config)

    # 현재 위치로 도착한 유체 입자가 이전 시각에 있었을 위치장을 한 번에 찾는다.
    prev_x = _clamp_world_positions(x - dt * velocity_u, config.width)
    prev_y = _clamp_world_positions(y - dt * velocity_v, config.height)
    state.dye_next[:, :] = sample_scalar_many(old_dye, prev_x, prev_y, config)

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
    u_xs = np.arange(config.nx + 1, dtype=np.float64) * config.dx
    u_ys = (np.arange(config.ny, dtype=np.float64) + 0.5) * config.dy
    u_x, u_y = np.meshgrid(u_xs, u_ys)
    u_velocity, v_velocity = sample_velocity_many(old_u, old_v, u_x, u_y, config)
    u_prev_x = _clamp_world_positions(u_x - dt * u_velocity, config.width)
    u_prev_y = _clamp_world_positions(u_y - dt * v_velocity, config.height)
    state.u_next[:, :] = sample_u_many(old_u, u_prev_x, u_prev_y, config)

    # v 성분은 가로 면 중심에서 정의된다. 각 v 면마다 이전 위치의 v 값을 가져온다.
    v_xs = (np.arange(config.nx, dtype=np.float64) + 0.5) * config.dx
    v_ys = np.arange(config.ny + 1, dtype=np.float64) * config.dy
    v_x, v_y = np.meshgrid(v_xs, v_ys)
    u_velocity, v_velocity = sample_velocity_many(old_u, old_v, v_x, v_y, config)
    v_prev_x = _clamp_world_positions(v_x - dt * u_velocity, config.width)
    v_prev_y = _clamp_world_positions(v_y - dt * v_velocity, config.height)
    state.v_next[:, :] = sample_v_many(old_v, v_prev_x, v_prev_y, config)

    # next 버퍼에 완성된 새 속도장을 현재 상태로 복사한다.
    state.u[:, :] = state.u_next
    state.v[:, :] = state.v_next

    # 이류 보간 때문에 벽 속도가 조금 생길 수 있으므로 마지막에 경계조건을 다시 적용한다.
    apply_boundaries(state, config)
