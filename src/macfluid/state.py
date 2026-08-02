from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import SimConfig


@dataclass
class FluidState:
    """한 순간의 유체 상태를 담는 배열 묶음.

    NumPy 배열은 모두 `[j, i]` 순서로 저장한다.
    `j`는 y 방향 행(row), `i`는 x 방향 열(column)이다.
    """

    # pressure[j, i]: 셀 중심 압력. 비압축성 조건을 맞추기 위한 보정장이다.
    pressure: np.ndarray

    # divergence[j, i]: 셀 중심 발산값. 0이면 해당 셀의 유입량과 유출량이 같다.
    divergence: np.ndarray

    # dye[j, i, rgb]: 셀 중심 RGB 염료 농도. 유체를 따라 움직이는 passive scalar다.
    dye: np.ndarray

    # u[j, i]: x 방향 속도 성분. 셀 중심이 아니라 세로 면(face)에 저장된다.
    u: np.ndarray

    # v[j, i]: y 방향 속도 성분. 셀 중심이 아니라 가로 면(face)에 저장된다.
    v: np.ndarray

    # *_next: 이류 계산 중 새 값을 임시 저장하는 버퍼. old/new 값이 섞이지 않게 분리한다.
    dye_next: np.ndarray
    u_next: np.ndarray
    v_next: np.ndarray

    def validate(self, config: SimConfig) -> None:
        """MAC Grid 배열 크기가 설정값과 일치하는지 확인한다.

        u는 좌우 면을 모두 포함해야 하므로 x 방향 크기가 nx + 1이고,
        v는 아래/위 면을 모두 포함해야 하므로 y 방향 크기가 ny + 1이다.
        """
        shapes = {
            "pressure": (config.ny, config.nx),
            "divergence": (config.ny, config.nx),
            "dye": (config.ny, config.nx, 3),
            "u": (config.ny, config.nx + 1),
            "v": (config.ny + 1, config.nx),
            "dye_next": (config.ny, config.nx, 3),
            "u_next": (config.ny, config.nx + 1),
            "v_next": (config.ny + 1, config.nx),
        }
        for name, expected in shapes.items():
            actual = getattr(self, name).shape
            if actual != expected:
                raise ValueError(f"{name} shape {actual} != {expected}")


def make_state(config: SimConfig) -> FluidState:
    """0으로 초기화된 유체 상태를 만든다."""
    # pressure/divergence는 셀 중심 스칼라장이므로 크기가 (ny, nx)다.
    pressure = np.zeros((config.ny, config.nx), dtype=np.float64)
    divergence = np.zeros_like(pressure)

    # dye는 셀마다 RGB 세 성분을 저장하므로 마지막 축 크기가 3이다.
    dye = np.zeros((config.ny, config.nx, 3), dtype=np.float64)

    # MAC Grid에서 u는 세로 면, v는 가로 면에 저장되어 압력/염료와 배열 크기가 다르다.
    u = np.zeros((config.ny, config.nx + 1), dtype=np.float64)
    v = np.zeros((config.ny + 1, config.nx), dtype=np.float64)
    return FluidState(
        pressure=pressure,
        divergence=divergence,
        dye=dye,
        u=u,
        v=v,
        dye_next=np.zeros_like(dye),
        u_next=np.zeros_like(u),
        v_next=np.zeros_like(v),
    )
