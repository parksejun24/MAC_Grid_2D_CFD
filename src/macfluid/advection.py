from __future__ import annotations

import numpy as np

from .boundaries import apply_boundaries
from .config import SimConfig
from .sampling import (
    bilinear_sample_grid_many,
    bilinear_sample_grid_many_with_bounds,
    sample_velocity_many,
)
from .state import FluidState


def _clamp_world_positions(values: np.ndarray, upper: float) -> np.ndarray:
    """역추적 좌표를 닫힌 물리 영역 안으로 제한한다."""
    return np.clip(values, 0.0, upper)


def _outside_domain(x: np.ndarray, y: np.ndarray, config: SimConfig) -> np.ndarray:
    return (x < 0.0) | (x > config.width) | (y < 0.0) | (y > config.height)


def _trace_rk2(
    u: np.ndarray,
    v: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    config: SimConfig,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """이류 직전의 속도장으로 중점 역추적하고 벽에서 잘린 경로를 표시한다."""
    velocity_u, velocity_v = sample_velocity_many(u, v, x, y, config)
    mid_x = x - 0.5 * dt * velocity_u
    mid_y = y - 0.5 * dt * velocity_v
    hits_wall = _outside_domain(mid_x, mid_y, config)

    mid_u, mid_v = sample_velocity_many(
        u,
        v,
        _clamp_world_positions(mid_x, config.width),
        _clamp_world_positions(mid_y, config.height),
        config,
    )
    departure_x = x - dt * mid_u
    departure_y = y - dt * mid_v
    hits_wall |= _outside_domain(departure_x, departure_y, config)
    return (
        _clamp_world_positions(departure_x, config.width),
        _clamp_world_positions(departure_y, config.height),
        hits_wall,
    )


def _advect_maccormack(
    field: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    config: SimConfig,
    dt: float,
    offset_x: float,
    offset_y: float,
) -> np.ndarray:
    """고정된 운반 속도로 왕복 이류한 뒤 출발점의 격자값 범위로 보정한다."""
    ny, nx = field.shape[:2]
    xs = (np.arange(nx, dtype=np.float64) + offset_x) * config.dx
    ys = (np.arange(ny, dtype=np.float64) + offset_y) * config.dy
    x, y = np.meshgrid(xs, ys)

    departure_x, departure_y, hits_wall = _trace_rk2(u, v, x, y, config, dt)
    predicted, lower, upper = bilinear_sample_grid_many_with_bounds(
        field, departure_x / config.dx - offset_x, departure_y / config.dy - offset_y
    )

    # 같은 속도장으로 시간 부호만 뒤집어 예측값을 원래 시각의 격자로 되돌린다.
    reverse_x, reverse_y, reverse_hits_wall = _trace_rk2(u, v, x, y, config, -dt)
    reversed_field = bilinear_sample_grid_many(
        predicted, reverse_x / config.dx - offset_x, reverse_y / config.dy - offset_y
    )
    corrected = predicted + 0.5 * (field - reversed_field)
    limited = np.clip(corrected, lower, upper)

    # 벽에서 잘린 경로는 왕복 오차 추정이 깨지므로 예측값을 사용한다.
    use_prediction = hits_wall | reverse_hits_wall
    if field.ndim == 3:
        use_prediction = use_prediction[..., None]
    return np.where(use_prediction, predicted, limited)


def advect_dye(state: FluidState, config: SimConfig, dt: float) -> None:
    """셀 중심의 RGB 염료를 RK2와 제한된 MacCormack 방식으로 이류한다."""
    state.dye_next[:, :] = _advect_maccormack(
        state.dye, state.u, state.v, config, dt, offset_x=0.5, offset_y=0.5
    )
    state.dye[:, :] = np.maximum(state.dye_next, 0.0)


def advect_velocity(state: FluidState, config: SimConfig, dt: float) -> None:
    """각 MAC 면의 속도를 RK2와 제한된 MacCormack 방식으로 이류한다."""
    # 두 성분 계산이 끝날 때까지 현재 속도장을 읽기 전용으로 쓴다.
    state.u_next[:, :] = _advect_maccormack(
        state.u, state.u, state.v, config, dt, offset_x=0.0, offset_y=0.5
    )
    state.v_next[:, :] = _advect_maccormack(
        state.v, state.u, state.v, config, dt, offset_x=0.5, offset_y=0.0
    )
    state.u[:, :] = state.u_next
    state.v[:, :] = state.v_next
    apply_boundaries(state, config)
