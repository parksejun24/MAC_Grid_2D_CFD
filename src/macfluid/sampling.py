from __future__ import annotations

import numpy as np

from .config import SimConfig


def bilinear_sample_grid(field: np.ndarray, gx: float, gy: float) -> np.ndarray:
    """격자 좌표 `(gx, gy)`에서 bilinear interpolation으로 값을 읽는다.

    `gx`, `gy`는 물리 좌표가 아니라 배열 인덱스 공간의 연속 좌표다.
    예를 들어 `gx=10.25`는 x 방향 10번 칸과 11번 칸 사이를 25% 지난 위치다.
    field가 RGB처럼 마지막 축을 가진 배열이어도 같은 가중치로 벡터값을 보간한다.
    """
    ny, nx = field.shape[:2]
    # 샘플 위치가 영역 밖으로 나가면 가장자리 값으로 고정해 안정적인 샘플을 만든다.
    gx = float(np.clip(gx, 0.0, max(nx - 1.0, 0.0)))
    gy = float(np.clip(gy, 0.0, max(ny - 1.0, 0.0)))

    # i0/j0는 왼쪽 아래에 해당하는 기준 격자점, i1/j1는 오른쪽 위 이웃이다.
    i0 = int(np.floor(gx))
    j0 = int(np.floor(gy))
    i1 = min(i0 + 1, nx - 1)
    j1 = min(j0 + 1, ny - 1)

    # tx/ty는 두 격자점 사이에서 얼마나 이동했는지 나타내는 0~1 보간 비율이다.
    tx = gx - i0
    ty = gy - j0

    # NumPy 저장 순서는 [j, i]이므로 y 인덱스가 먼저 온다.
    a = field[j0, i0]
    b = field[j0, i1]
    c = field[j1, i0]
    d = field[j1, i1]
    return (
        (1.0 - tx) * (1.0 - ty) * a
        + tx * (1.0 - ty) * b
        + (1.0 - tx) * ty * c
        + tx * ty * d
    )


def bilinear_sample_grid_many(field: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """여러 격자 좌표를 한 번에 bilinear interpolation으로 샘플링한다.

    `bilinear_sample_grid()`와 같은 보간식을 쓰지만, `gx`와 `gy`가 배열이다.
    Python 반복문 대신 NumPy가 전체 격자를 C 레벨에서 처리하므로 인터랙티브 실행 속도가
    크게 좋아진다. field가 RGB 염료처럼 마지막 채널 축을 가져도 그대로 보간된다.
    """
    samples, tx, ty = _bilinear_stencil_many(field, gx, gy)
    return _blend_bilinear(samples, tx, ty)


def bilinear_sample_grid_many_with_bounds(
    field: np.ndarray, gx: np.ndarray, gy: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """보간값과 출발점 스텐실의 최솟값/최댓값을 반환한다."""
    samples, tx, ty = _bilinear_stencil_many(field, gx, gy)
    a, b, c, d = samples
    lower = np.minimum(np.minimum(a, b), np.minimum(c, d))
    upper = np.maximum(np.maximum(a, b), np.maximum(c, d))
    return _blend_bilinear(samples, tx, ty), lower, upper


def _bilinear_stencil_many(
    field: np.ndarray, gx: np.ndarray, gy: np.ndarray
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray, np.ndarray]:
    ny, nx = field.shape[:2]
    gx_clamped = np.clip(gx, 0.0, max(nx - 1.0, 0.0))
    gy_clamped = np.clip(gy, 0.0, max(ny - 1.0, 0.0))

    i0 = np.floor(gx_clamped).astype(np.intp)
    j0 = np.floor(gy_clamped).astype(np.intp)
    i1 = np.minimum(i0 + 1, nx - 1)
    j1 = np.minimum(j0 + 1, ny - 1)

    tx = gx_clamped - i0
    ty = gy_clamped - j0

    a = field[j0, i0]
    b = field[j0, i1]
    c = field[j1, i0]
    d = field[j1, i1]

    if field.ndim > 2:
        tx = tx[..., None]
        ty = ty[..., None]

    return (a, b, c, d), tx, ty


def _blend_bilinear(
    samples: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    tx: np.ndarray,
    ty: np.ndarray,
) -> np.ndarray:
    a, b, c, d = samples
    return (
        (1.0 - tx) * (1.0 - ty) * a
        + tx * (1.0 - ty) * b
        + (1.0 - tx) * ty * c
        + tx * ty * d
    )


def sample_scalar(field: np.ndarray, x: float, y: float, config: SimConfig) -> np.ndarray:
    """셀 중심에 저장된 스칼라장/염료장을 물리 좌표 `(x, y)`에서 샘플링한다."""
    # 셀 중심은 x=(i+0.5)dx, y=(j+0.5)dy이므로 배열 좌표로 바꿀 때 0.5를 뺀다.
    gx = x / config.dx - 0.5
    gy = y / config.dy - 0.5
    return bilinear_sample_grid(field, gx, gy)


def sample_u(u: np.ndarray, x: float, y: float, config: SimConfig) -> float:
    """물리 좌표 `(x, y)`에서 x 방향 속도 성분 u를 샘플링한다."""
    # u는 x=i*dx, y=(j+0.5)*dy 위치에 있으므로 x에는 0.5 오프셋이 없다.
    gx = x / config.dx
    gy = y / config.dy - 0.5
    return float(bilinear_sample_grid(u, gx, gy))


def sample_scalar_many(
    field: np.ndarray, x: np.ndarray, y: np.ndarray, config: SimConfig
) -> np.ndarray:
    """셀 중심 스칼라장/염료장을 여러 물리 좌표에서 한 번에 샘플링한다."""
    gx = x / config.dx - 0.5
    gy = y / config.dy - 0.5
    return bilinear_sample_grid_many(field, gx, gy)


def sample_u_many(u: np.ndarray, x: np.ndarray, y: np.ndarray, config: SimConfig) -> np.ndarray:
    """x 방향 속도 u를 여러 물리 좌표에서 한 번에 샘플링한다."""
    gx = x / config.dx
    gy = y / config.dy - 0.5
    return bilinear_sample_grid_many(u, gx, gy)


def sample_v(v: np.ndarray, x: float, y: float, config: SimConfig) -> float:
    """물리 좌표 `(x, y)`에서 y 방향 속도 성분 v를 샘플링한다."""
    # v는 x=(i+0.5)*dx, y=j*dy 위치에 있으므로 y에는 0.5 오프셋이 없다.
    gx = x / config.dx - 0.5
    gy = y / config.dy
    return float(bilinear_sample_grid(v, gx, gy))


def sample_v_many(v: np.ndarray, x: np.ndarray, y: np.ndarray, config: SimConfig) -> np.ndarray:
    """y 방향 속도 v를 여러 물리 좌표에서 한 번에 샘플링한다."""
    gx = x / config.dx - 0.5
    gy = y / config.dy
    return bilinear_sample_grid_many(v, gx, gy)


def sample_velocity(
    u: np.ndarray,
    v: np.ndarray,
    x: float,
    y: float,
    config: SimConfig,
) -> np.ndarray:
    """물리 좌표에서 전체 2D 속도 벡터 `[u, v]`를 샘플링한다."""
    return np.array([sample_u(u, x, y, config), sample_v(v, x, y, config)])


def sample_velocity_many(
    u: np.ndarray,
    v: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    config: SimConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """여러 물리 좌표에서 전체 2D 속도 성분 `(u, v)`를 한 번에 샘플링한다."""
    return sample_u_many(u, x, y, config), sample_v_many(v, x, y, config)
