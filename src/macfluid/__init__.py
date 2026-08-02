# 패키지 사용자가 `from macfluid import SimConfig, step`처럼 핵심 API를 바로 가져오게 한다.
# 실제 구현은 각 모듈에 나뉘어 있고, 이 파일은 편의용 재수출(re-export) 표면이다.
from .advection import advect_dye, advect_velocity
from .boundaries import apply_boundaries
from .config import SimConfig
from .grid import cell_center_xy, screen_to_world, u_face_center_xy, v_face_center_xy
from .interaction import MouseInput, apply_mouse_force, inject_mouse_dye
from .operators import compute_divergence
from .pressure import project, solve_pressure_jacobi
from .sampling import sample_scalar, sample_u, sample_v, sample_velocity
from .simulation import step
from .state import FluidState, make_state

__all__ = [
    # 설정/상태/입력 데이터 구조
    "SimConfig",
    "FluidState",
    "MouseInput",
    "make_state",
    # 좌표 변환 helper
    "cell_center_xy",
    "u_face_center_xy",
    "v_face_center_xy",
    "screen_to_world",
    # 물리 연산
    "apply_boundaries",
    "compute_divergence",
    "solve_pressure_jacobi",
    "project",
    # 보간/샘플링
    "sample_scalar",
    "sample_u",
    "sample_v",
    "sample_velocity",
    # 이류와 상호작용
    "advect_dye",
    "advect_velocity",
    "apply_mouse_force",
    "inject_mouse_dye",
    # 한 프레임 업데이트와 렌더링
    "step",
    "render_dye",
]


def __getattr__(name: str):
    """render 모듈은 필요할 때만 import해 기본 패키지 import 비용을 줄인다."""
    if name == "render_dye":
        from .render import render_dye

        return render_dye
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
