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
    """시뮬레이션을 한 시간 스텝 전진시킨다.

    순서는 `외력 -> 경계조건 -> 속도 이류 -> 압력 투영 -> 염료 이류 -> 염료 주입 -> 감쇠`다.
    이 함수는 여러 물리 연산을 operator splitting 방식으로 조립하는 최상위 루틴이다.
    """
    pre_projection_divergence = 0.0

    # 1. 마우스를 누르고 있으면 주변 속도 면에 외력을 더한다.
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

    # 2. 외력이 벽 통과 속도를 만들 수 있으므로 닫힌 벽 조건을 적용한다.
    apply_boundaries(state, config)

    # 3. 속도장이 자기 자신을 따라 이동하도록 Semi-Lagrangian 이류를 수행한다.
    advect_velocity(state, config, dt)

    # 4. 이류 보간 후 경계 속도가 흔들릴 수 있어 다시 벽 조건을 맞춘다.
    apply_boundaries(state, config)

    # 5. 압력 투영 전 발산을 기록한다. 이 값은 현재 속도가 얼마나 압축성처럼 보이는지 나타낸다.
    state.divergence[:, :] = compute_divergence(state.u, state.v, config)
    pre_projection_divergence = float(np.max(np.abs(state.divergence)))

    # 6. 압력장을 풀고 압력 구배를 빼서 div(u)=0에 가까운 속도장으로 투영한다.
    before, after = project(state, config, dt)

    # 7. 보정된 비압축성 속도장을 따라 염료를 이동시킨다.
    advect_dye(state, config, dt)

    # 8. 마우스를 누르고 있으면 현재 위치에 새 염료를 넣는다.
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

    # 9. 염료가 영원히 남지 않도록 지수 감쇠를 적용한다.
    state.dye *= float(np.exp(-config.dye_decay * dt))

    # 검증/디버깅을 위해 압력 투영 전후의 최대 발산 값을 반환한다.
    return {
        "pre_projection_divergence": pre_projection_divergence,
        "projection_before": before,
        "projection_after": after,
    }
