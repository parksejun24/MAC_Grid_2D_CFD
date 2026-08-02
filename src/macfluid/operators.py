from __future__ import annotations

import numpy as np

from .config import SimConfig


def compute_divergence(u: np.ndarray, v: np.ndarray, config: SimConfig) -> np.ndarray:
    """셀 중심에서 속도장의 발산 `du/dx + dv/dy`를 계산한다.

    비압축성 유체는 각 셀에서 들어오는 유량과 나가는 유량이 같아야 하므로
    이 값이 0에 가까워야 한다. MAC Grid에서는 셀 양쪽 면 속도가 배열에
    직접 저장되어 있어 단순 차분으로 발산을 구할 수 있다.
    """
    # u[:, 1:] - u[:, :-1]는 각 셀의 오른쪽 u 면 속도 - 왼쪽 u 면 속도다.
    # v[1:, :] - v[:-1, :]는 각 셀의 위쪽 v 면 속도 - 아래쪽 v 면 속도다.
    return (u[:, 1:] - u[:, :-1]) / config.dx + (v[1:, :] - v[:-1, :]) / config.dy


def cell_centered_velocity(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """면에 저장된 MAC 속도를 셀 중심 속도로 평균해 변환한다.

    렌더링이나 속도 크기 계산은 셀 중심 값이 보기 편하므로,
    왼쪽/오른쪽 u와 아래/위 v를 평균한다.
    """
    uc = 0.5 * (u[:, 1:] + u[:, :-1])
    vc = 0.5 * (v[1:, :] + v[:-1, :])
    return uc, vc
