from __future__ import annotations

from .config import SimConfig
from .state import FluidState


def apply_boundaries(
    state_or_u: FluidState | np.ndarray,
    config: SimConfig | None = None,
    v: np.ndarray | None = None,
) -> None:
    """닫힌 박스의 no-penetration 속도 경계조건을 적용한다.

    비압축성 유체를 우선 검증하기 위해 벽을 통과하는 법선 방향 속도만 0으로 만든다.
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

    # u[:, 0]과 u[:, -1]은 각각 왼쪽/오른쪽 벽 그 자체의 세로 면 속도다.
    # 닫힌 벽을 통과하는 실제 유량은 없어야 하므로 벽 면 법선 속도는 0으로 둔다.
    u_arr[:, 0] = 0.0
    u_arr[:, -1] = 0.0

    # v[0, :]와 v[-1, :]은 각각 아래/위 벽 그 자체의 가로 면 속도다.
    # 아래/위 벽을 관통하는 y 방향 실제 유량도 0으로 막는다.
    v_arr[0, :] = 0.0
    v_arr[-1, :] = 0.0
