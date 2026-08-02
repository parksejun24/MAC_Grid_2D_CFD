from __future__ import annotations

from .config import SimConfig


def cell_center_xy(config: SimConfig, i: int, j: int) -> tuple[float, float]:
    """셀 중심 `(i, j)`의 물리 좌표를 반환한다.

    압력, 발산, 염료는 셀 중심에 있으므로 반 셀만큼 이동한 위치가 실제 샘플 위치다.
    """
    return (i + 0.5) * config.dx, (j + 0.5) * config.dy


def u_face_center_xy(config: SimConfig, i: int, j: int) -> tuple[float, float]:
    """u 속도 성분이 저장된 세로 면 중심의 물리 좌표를 반환한다."""
    return i * config.dx, (j + 0.5) * config.dy


def v_face_center_xy(config: SimConfig, i: int, j: int) -> tuple[float, float]:
    """v 속도 성분이 저장된 가로 면 중심의 물리 좌표를 반환한다."""
    return (i + 0.5) * config.dx, j * config.dy


def screen_to_world(
    config: SimConfig,
    mouse_x: float,
    mouse_y: float,
    screen_width: int,
    screen_height: int,
) -> tuple[float, float]:
    """화면 마우스 좌표를 시뮬레이션 물리 좌표로 바꾼다.

    일반 화면 좌표는 왼쪽 위가 원점이고 y가 아래로 증가한다.
    시뮬레이션 좌표는 왼쪽 아래가 원점이고 y가 위로 증가하므로 y축을 뒤집는다.
    """
    if screen_width <= 0 or screen_height <= 0:
        raise ValueError("screen dimensions must be positive")
    # 마우스가 화면 바깥으로 나가도 물리 영역 안으로 제한한다.
    sx = min(max(mouse_x, 0.0), float(screen_width))
    sy = min(max(mouse_y, 0.0), float(screen_height))
    x = sx / screen_width * config.width
    y = (1.0 - sy / screen_height) * config.height
    return x, y
