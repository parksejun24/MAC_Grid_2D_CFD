from __future__ import annotations

import numpy as np

from .boundaries import apply_boundaries
from .config import SimConfig
from .operators import compute_divergence
from .state import FluidState


def _pressure_neighbor_count(shape: tuple[int, int]) -> np.ndarray:
    """각 압력 셀이 실제로 맞닿은 이웃 셀 개수를 계산한다.

    닫힌 벽 바깥에는 실제 유체 셀이 없으므로 압력 Poisson 방정식에서
    도메인 내부 이웃만 사용한다. 내부 셀은 이웃이 4개, 모서리가 아닌 경계 셀은
    3개, 코너 셀은 2개다. 이렇게 경계 셀도 직접 풀어야 벽 근처 발산까지
    압력 투영이 보정할 수 있다.
    """
    ny, nx = shape
    count = np.full((ny, nx), 4.0, dtype=np.float64)
    count[:, 0] -= 1.0
    count[:, -1] -= 1.0
    count[0, :] -= 1.0
    count[-1, :] -= 1.0
    return count


def solve_pressure_jacobi(
    pressure: np.ndarray,
    divergence: np.ndarray,
    config: SimConfig,
    dt: float,
    iterations: int | None = None,
) -> None:
    """Jacobi 반복으로 압력 Poisson 방정식을 푼다.

    압력 투영은 임시 속도 `u*`에서 압력 구배를 빼서 `div(u)=0`에 가깝게 만든다.
    그 압력은 `laplacian(p) = rho / dt * div(u*)`를 만족해야 하므로,
    여기서는 정사각형 격자용 5점 Laplacian을 Jacobi 방식으로 반복 계산한다.
    """
    count = config.pressure_iterations if iterations is None else iterations

    # p_old는 이전 반복 압력, p_new는 이번 반복에서 계산되는 새 압력이다.
    # 입력 pressure를 초기 추정값으로 쓰지 않고 매 투영마다 0에서 시작해 예측 가능성을 높인다.
    p_old = np.zeros_like(pressure)
    p_new = np.zeros_like(pressure)

    # rhs는 Poisson 방정식의 우변이다. 발산이 큰 셀일수록 더 큰 압력 보정이 필요하다.
    rhs = config.rho / dt * divergence
    h2 = config.h * config.h

    neighbor_count = _pressure_neighbor_count(pressure.shape)

    for _ in range(count):
        # 모든 셀의 실제 내부 이웃 압력 합을 만든다.
        # 경계 바깥 ghost pressure를 복사하지 않고, 존재하는 유체 셀 이웃만 더한다.
        neighbor_sum = np.zeros_like(pressure)
        neighbor_sum[:, :-1] += p_old[:, 1:]
        neighbor_sum[:, 1:] += p_old[:, :-1]
        neighbor_sum[:-1, :] += p_old[1:, :]
        neighbor_sum[1:, :] += p_old[:-1, :]

        # 내부 셀은 4개 이웃 평균, 경계 셀은 2~3개 이웃 평균으로 Jacobi update를 한다.
        # 이 finite-volume 형태는 벽 근처 셀의 발산도 압력 방정식에 직접 반영한다.
        p_new[:, :] = (neighbor_sum - h2 * rhs) / neighbor_count

        # 배열 전체를 복사하지 않고 참조만 교환해 다음 반복의 old/new 역할을 바꾼다.
        p_old, p_new = p_new, p_old

    pressure[:, :] = p_old

    # 압력은 상수만큼 더해도 압력 구배가 같으므로 물리적으로 동일하다.
    # 평균을 0으로 맞추면 수치값이 불필요하게 떠다니지 않아 디버깅하기 쉽다.
    pressure -= float(np.mean(pressure))


def subtract_pressure_gradient(
    u: np.ndarray,
    v: np.ndarray,
    pressure: np.ndarray,
    config: SimConfig,
    dt: float,
) -> None:
    """압력 구배를 속도에서 빼 비압축성 속도장으로 보정한다.

    식은 `u_new = u* - dt/rho * grad(p)`이다.
    압력이 높은 곳에서 낮은 곳 방향으로 속도가 조정되며,
    이 조정 결과로 셀마다 유입량과 유출량 차이가 줄어든다.
    """
    # u는 셀의 좌우 압력 차이를 이용해 내부 세로 면만 보정한다.
    u[:, 1:-1] -= dt / config.rho * (pressure[:, 1:] - pressure[:, :-1]) / config.dx

    # v는 셀의 아래/위 압력 차이를 이용해 내부 가로 면만 보정한다.
    v[1:-1, :] -= dt / config.rho * (pressure[1:, :] - pressure[:-1, :]) / config.dy


def project(state: FluidState, config: SimConfig, dt: float) -> tuple[float, float]:
    """압력 투영 전체 과정을 수행하고 투영 전후 최대 발산을 반환한다."""
    # 투영 전에도 벽 통과 속도를 제거해 Poisson 문제의 입력을 닫힌 영역 조건에 맞춘다.
    apply_boundaries(state, config)

    # 현재 임시 속도장의 발산을 계산한다. 이 값이 압력 방정식의 입력이다.
    state.divergence[:, :] = compute_divergence(state.u, state.v, config)
    before = float(np.max(np.abs(state.divergence)))

    # 발산을 없애기 위해 필요한 압력장을 반복적으로 구한다.
    solve_pressure_jacobi(state.pressure, state.divergence, config, dt)

    # 구한 압력의 기울기를 속도에서 빼서 비압축성 조건을 회복한다.
    subtract_pressure_gradient(state.u, state.v, state.pressure, config, dt)

    # 압력 보정 후 경계가 다시 흔들릴 수 있으므로 닫힌 벽 조건을 재적용한다.
    apply_boundaries(state, config)
    state.divergence[:, :] = compute_divergence(state.u, state.v, config)
    after = float(np.max(np.abs(state.divergence)))
    return before, after
