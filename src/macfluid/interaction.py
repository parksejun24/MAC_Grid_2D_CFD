from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .boundaries import apply_boundaries
from .config import SimConfig
from .state import FluidState


@dataclass(frozen=True)
class MouseInput:
    """한 프레임에서 마우스가 유체에 주는 입력 정보."""

    # pressed: True일 때만 힘과 염료가 실제로 주입된다.
    pressed: bool

    # position: 시뮬레이션 물리 좌표계의 마우스 위치 `[x, y]`.
    position: np.ndarray

    # velocity: 마우스 이동 속도 `[vx, vy]`. 힘의 방향과 크기를 정한다.
    velocity: np.ndarray

    # color: 주입할 RGB 염료 색. None이면 simulation.step()에서 기본색을 사용한다.
    color: np.ndarray | None = None


def _clamped_mouse_velocity(config: SimConfig, mouse_velocity: np.ndarray) -> np.ndarray:
    """마우스 속도를 안전한 최대 속도 이하로 제한한다."""
    velocity = np.asarray(mouse_velocity, dtype=np.float64)
    speed = float(np.linalg.norm(velocity))
    if speed > config.max_force_speed:
        # 방향은 유지하고 크기만 max_force_speed로 줄인다.
        velocity = velocity * (config.max_force_speed / speed)
    return velocity


def _weight_many(distance_sq: np.ndarray, radius: float) -> np.ndarray:
    """여러 위치의 가우시안 가중치를 한 번에 계산한다."""
    return np.exp(-distance_sq / (2.0 * radius * radius))


def apply_mouse_force(
    state: FluidState,
    config: SimConfig,
    mouse_pos: np.ndarray,
    mouse_velocity: np.ndarray,
    radius: float,
    strength: float,
    dt: float,
) -> None:
    """마우스 이동 방향으로 주변 속도장에 외력을 더한다.

    마우스 위치 근처의 u/v 면에 각각 x/y 방향 힘을 넣는다.
    가우시안 가중치를 사용하므로 중심에서는 강하고 반경 밖으로 갈수록 부드럽게 약해진다.
    """
    pos = np.asarray(mouse_pos, dtype=np.float64)
    velocity = _clamped_mouse_velocity(config, mouse_velocity)

    # 3 sigma 밖의 가우시안 값은 매우 작으므로 계산량을 줄이기 위해 끊는다.
    cutoff_sq = (3.0 * radius) ** 2

    # u 배열은 x 방향 속도이므로 마우스 속도의 x 성분만 더한다.
    u_xs = np.arange(config.nx + 1, dtype=np.float64) * config.dx
    u_ys = (np.arange(config.ny, dtype=np.float64) + 0.5) * config.dy
    u_x, u_y = np.meshgrid(u_xs, u_ys)
    u_dist_sq = (u_x - pos[0]) ** 2 + (u_y - pos[1]) ** 2
    u_mask = u_dist_sq <= cutoff_sq
    state.u[u_mask] += strength * velocity[0] * _weight_many(u_dist_sq[u_mask], radius) * dt

    # v 배열은 y 방향 속도이므로 마우스 속도의 y 성분만 더한다.
    v_xs = (np.arange(config.nx, dtype=np.float64) + 0.5) * config.dx
    v_ys = np.arange(config.ny + 1, dtype=np.float64) * config.dy
    v_x, v_y = np.meshgrid(v_xs, v_ys)
    v_dist_sq = (v_x - pos[0]) ** 2 + (v_y - pos[1]) ** 2
    v_mask = v_dist_sq <= cutoff_sq
    state.v[v_mask] += strength * velocity[1] * _weight_many(v_dist_sq[v_mask], radius) * dt

    # 외력이 벽을 통과하는 속도를 만들 수 있으므로 즉시 경계조건을 적용한다.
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
    """마우스 주변 셀 중심에 RGB 염료를 주입한다."""
    pos = np.asarray(mouse_pos, dtype=np.float64)
    rgb = np.asarray(color, dtype=np.float64)
    if rgb.shape != (3,):
        raise ValueError("color must have shape (3,)")
    cutoff_sq = (3.0 * radius) ** 2

    # 염료는 셀 중심에 저장되므로 마우스 반경과 겹치는 셀 인덱스 범위만 순회한다.
    # `-0.5`는 물리 좌표를 셀 중심 기준 배열 좌표로 바꾸기 위한 오프셋이다.
    i_min = max(0, int(np.floor((pos[0] - 3.0 * radius) / config.dx - 0.5)))
    i_max = min(config.nx - 1, int(np.ceil((pos[0] + 3.0 * radius) / config.dx - 0.5)))
    j_min = max(0, int(np.floor((pos[1] - 3.0 * radius) / config.dy - 0.5)))
    j_max = min(config.ny - 1, int(np.ceil((pos[1] + 3.0 * radius) / config.dy - 0.5)))

    xs = (np.arange(i_min, i_max + 1, dtype=np.float64) + 0.5) * config.dx
    ys = (np.arange(j_min, j_max + 1, dtype=np.float64) + 0.5) * config.dy
    x, y = np.meshgrid(xs, ys)
    dist_sq = (x - pos[0]) ** 2 + (y - pos[1]) ** 2
    mask = dist_sq <= cutoff_sq
    weights = _weight_many(dist_sq, radius)
    state.dye[j_min : j_max + 1, i_min : i_max + 1] += (
        rate * weights[:, :, None] * mask[:, :, None] * rgb[None, None, :] * dt
    )

    # 렌더링 포화와 수치 폭주를 막기 위해 염료 농도를 제한한다.
    np.clip(state.dye, 0.0, config.max_dye_value, out=state.dye)
