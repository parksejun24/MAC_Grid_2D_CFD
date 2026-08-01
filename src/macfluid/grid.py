from __future__ import annotations

from .config import SimConfig


def cell_center_xy(config: SimConfig, i: int, j: int) -> tuple[float, float]:
    return (i + 0.5) * config.dx, (j + 0.5) * config.dy


def u_face_center_xy(config: SimConfig, i: int, j: int) -> tuple[float, float]:
    return i * config.dx, (j + 0.5) * config.dy


def v_face_center_xy(config: SimConfig, i: int, j: int) -> tuple[float, float]:
    return (i + 0.5) * config.dx, j * config.dy


def screen_to_world(
    config: SimConfig,
    mouse_x: float,
    mouse_y: float,
    screen_width: int,
    screen_height: int,
) -> tuple[float, float]:
    if screen_width <= 0 or screen_height <= 0:
        raise ValueError("screen dimensions must be positive")
    sx = min(max(mouse_x, 0.0), float(screen_width))
    sy = min(max(mouse_y, 0.0), float(screen_height))
    x = sx / screen_width * config.width
    y = (1.0 - sy / screen_height) * config.height
    return x, y
