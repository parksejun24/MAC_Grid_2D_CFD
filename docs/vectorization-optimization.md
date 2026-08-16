# NumPy 벡터화를 이용한 인터랙티브 CFD 속도 최적화 설명

이 문서는 `python -m macfluid.interactive`로 유체를 직접 휘저을 때 프레임 속도가 느렸던 문제를 어떻게 최적화했는지 설명한다.

이번 최적화의 핵심은 GPU를 바로 도입하기 전에, 먼저 Python 이중 반복문을 NumPy 벡터 연산으로 바꾼 것이다. 물리 모델은 그대로 유지했다. 바뀐 것은 “같은 계산을 어떤 실행 방식으로 수행하느냐”다.

최적화 대상 파일은 다음 세 개다.

- `/Users/parksejun/Documents/MAC_Grid_2D_CFD/src/macfluid/sampling.py`
- `/Users/parksejun/Documents/MAC_Grid_2D_CFD/src/macfluid/advection.py`
- `/Users/parksejun/Documents/MAC_Grid_2D_CFD/src/macfluid/interaction.py`

## 1. 왜 느렸는가

이 프로젝트는 2D MAC Grid 기반 CFD다. 압력, 염료, 속도 성분은 격자 배열에 저장된다.

- 염료 `dye`: 셀 중심에 저장된다.
- x 방향 속도 `u`: 셀의 좌우 면에 저장된다.
- y 방향 속도 `v`: 셀의 아래위 면에 저장된다.
- 압력 `pressure`: 셀 중심에 저장된다.

이런 격자 기반 유체 시뮬레이션은 대부분 다음 형태의 계산을 한다.

```python
for j in range(ny):
    for i in range(nx):
        # i, j 위치에서 같은 종류의 수식을 계산한다.
        ...
```

예를 들어 염료 이류에서는 모든 셀 중심마다 다음 일을 반복한다.

1. 현재 셀 중심의 물리 좌표 `(x, y)`를 구한다.
2. 그 위치의 속도 `(u, v)`를 보간해서 샘플링한다.
3. `prev_x = x - dt * u`, `prev_y = y - dt * v`로 이전 위치를 역추적한다.
4. 이전 위치에 있던 염료값을 bilinear interpolation으로 읽어 현재 셀의 새 값으로 쓴다.

물리적으로는 맞다. 하지만 Python에서 이중 반복문으로 구현하면 매우 느려진다.

## 2. Python 루프가 느린 이유

Python의 `for` 루프는 각 셀마다 인터프리터가 다음 과정을 반복한다.

- 루프 변수 `i`, `j` 갱신
- 함수 호출
- 타입 확인
- NumPy scalar 생성
- Python 객체 접근
- 다시 다음 셀로 이동

64x64 격자는 4096개 셀이다. 128x128 격자는 16384개 셀이다. 속도 이류는 `u`와 `v`를 따로 계산하므로 대략 그 두 배 가까운 위치를 훑는다. 여기에 매 위치마다 `sample_velocity()`, `sample_u()`, `sample_v()` 같은 함수 호출까지 들어가면 프레임마다 수만 번의 Python 작업이 발생한다.

중요한 점은 실제 수학 계산 자체가 엄청 복잡해서 느린 것이 아니라, 같은 작은 계산을 Python이 너무 많이 반복해서 느린 경우가 많다는 것이다.

## 3. NumPy 벡터화란 무엇인가

NumPy 벡터화는 “셀 하나씩 계산하지 말고, 배열 전체를 한 번의 연산처럼 계산하자”는 방식이다.

예를 들어 다음 코드는 Python 루프 방식이다.

```python
for j in range(ny):
    for i in range(nx):
        out[j, i] = a[j, i] + b[j, i]
```

같은 계산을 NumPy로 쓰면 다음처럼 된다.

```python
out[:, :] = a + b
```

두 코드는 수학적으로 같은 일을 한다. 하지만 실행 방식은 다르다.

- Python 루프: 셀마다 Python 인터프리터가 하나씩 처리한다.
- NumPy 벡터화: 배열 전체 연산을 NumPy 내부의 C 코드가 빠르게 처리한다.

즉, 벡터화는 물리 모델을 바꾸는 것이 아니라 실행 단위를 바꾸는 최적화다.

## 4. GPU와의 관계

GPU는 수많은 위치에서 같은 계산을 동시에 처리하는 데 강하다. CFD 격자 계산은 GPU 친화적이다.

하지만 현재 프로젝트에서 먼저 해야 할 일은 GPU 이전에 계산 구조를 배열 중심으로 바꾸는 것이었다. 이유는 다음과 같다.

1. Python 이중 루프가 남아 있으면 GPU로 옮기기 어렵다.
2. NumPy 벡터화만으로도 큰 속도 향상을 얻을 수 있다.
3. 벡터화된 구조는 나중에 CuPy, PyTorch, JAX, Metal backend 등으로 옮기기 쉽다.

즉, 이번 최적화는 “GPU를 쓰지 않는 최적화”이면서 동시에 “GPU로 가기 쉬운 구조를 만드는 작업”이다.

## 5. 최적화 전후 성능 측정

현재 코드에서 측정한 결과는 다음과 같다.

```text
fast:    64x64,  pressure_iterations=120 -> 223.30 steps/sec
quality: 96x96,  pressure_iterations=220 -> 64.79 steps/sec
high:    128x128, pressure_iterations=260 -> 34.28 steps/sec
```

여기서 `steps/sec`는 렌더링을 제외한 순수 시뮬레이션 스텝 처리 속도다. 실제 GUI 프레임 속도는 Tkinter 이미지 변환과 화면 그리기 시간도 포함하므로 이보다 낮을 수 있다.

## 6. 보간 함수 최적화

Semi-Lagrangian 이류에서는 임의 위치의 값을 읽어야 한다. 이때 bilinear interpolation을 사용한다.

기존 함수는 한 점만 샘플링했다.

```python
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
```

이 함수는 수식 자체는 좋지만, 격자 전체를 처리할 때 셀마다 한 번씩 호출해야 했다. 그래서 여러 좌표를 한 번에 처리하는 배열 버전을 추가했다.

```python
def bilinear_sample_grid_many(field: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """여러 격자 좌표를 한 번에 bilinear interpolation으로 샘플링한다.

    `bilinear_sample_grid()`와 같은 보간식을 쓰지만, `gx`와 `gy`가 배열이다.
    Python 반복문 대신 NumPy가 전체 격자를 C 레벨에서 처리하므로 인터랙티브 실행 속도가
    크게 좋아진다. field가 RGB 염료처럼 마지막 채널 축을 가져도 그대로 보간된다.
    """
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

    return (
        (1.0 - tx) * (1.0 - ty) * a
        + tx * (1.0 - ty) * b
        + (1.0 - tx) * ty * c
        + tx * ty * d
    )
```

### 이 코드가 하는 일

`gx`와 `gy`는 이제 숫자 하나가 아니라 배열이다. 예를 들어 `gx.shape == (96, 96)`, `gy.shape == (96, 96)`일 수 있다. 배열의 각 원소는 각각의 셀에서 샘플링할 격자 좌표다.

```python
gx_clamped = np.clip(gx, 0.0, max(nx - 1.0, 0.0))
gy_clamped = np.clip(gy, 0.0, max(ny - 1.0, 0.0))
```

이 부분은 모든 샘플 좌표를 한 번에 영역 내부로 제한한다. 이전에는 셀 하나마다 `np.clip()`을 호출했다. 이제는 좌표장 전체를 한 번에 처리한다.

```python
i0 = np.floor(gx_clamped).astype(np.intp)
j0 = np.floor(gy_clamped).astype(np.intp)
i1 = np.minimum(i0 + 1, nx - 1)
j1 = np.minimum(j0 + 1, ny - 1)
```

이 부분은 각 샘플 위치 주변의 네 격자점을 구한다.

예를 들어 어떤 위치의 `gx`가 `10.25`, `gy`가 `7.6`이라면:

- `i0 = 10`
- `i1 = 11`
- `j0 = 7`
- `j1 = 8`

배열 버전에서는 이 계산을 모든 샘플 위치에 대해 동시에 한다.

```python
a = field[j0, i0]
b = field[j0, i1]
c = field[j1, i0]
d = field[j1, i1]
```

이 부분은 NumPy의 advanced indexing을 사용한다. `j0`, `i0`가 배열이면 `field[j0, i0]`도 배열이 된다. 즉, 모든 샘플 위치의 왼쪽 아래 값 `a`를 한 번에 모은다.

```python
if field.ndim > 2:
    tx = tx[..., None]
    ty = ty[..., None]
```

염료장은 shape이 `(ny, nx, 3)`이다. 마지막 `3`은 RGB 채널이다. 반면 `tx`, `ty`는 `(ny, nx)`다. RGB에 같은 보간 가중치를 적용하려면 `tx`, `ty`를 `(ny, nx, 1)`로 바꿔야 한다. 이때 `None`을 추가하면 NumPy broadcasting이 RGB 채널에 같은 가중치를 자동으로 적용한다.

## 7. 좌표 변환 함수도 배열 버전으로 확장

MAC Grid에서는 저장 위치에 따라 배열 좌표 변환식이 다르다.

- 셀 중심 스칼라: `gx = x / dx - 0.5`, `gy = y / dy - 0.5`
- u 속도면: `gx = x / dx`, `gy = y / dy - 0.5`
- v 속도면: `gx = x / dx - 0.5`, `gy = y / dy`

한 점 샘플링 함수는 그대로 유지하고, 여러 점 샘플링 함수를 추가했다.

```python
def sample_scalar_many(field: np.ndarray, x: np.ndarray, y: np.ndarray, config: SimConfig) -> np.ndarray:
    """셀 중심 스칼라장/염료장을 여러 물리 좌표에서 한 번에 샘플링한다."""
    gx = x / config.dx - 0.5
    gy = y / config.dy - 0.5
    return bilinear_sample_grid_many(field, gx, gy)


def sample_u_many(u: np.ndarray, x: np.ndarray, y: np.ndarray, config: SimConfig) -> np.ndarray:
    """x 방향 속도 u를 여러 물리 좌표에서 한 번에 샘플링한다."""
    gx = x / config.dx
    gy = y / config.dy - 0.5
    return bilinear_sample_grid_many(u, gx, gy)


def sample_v_many(v: np.ndarray, x: np.ndarray, y: np.ndarray, config: SimConfig) -> np.ndarray:
    """y 방향 속도 v를 여러 물리 좌표에서 한 번에 샘플링한다."""
    gx = x / config.dx - 0.5
    gy = y / config.dy
    return bilinear_sample_grid_many(v, gx, gy)


def sample_velocity_many(
    u: np.ndarray,
    v: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    config: SimConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """여러 물리 좌표에서 전체 2D 속도 성분 `(u, v)`를 한 번에 샘플링한다."""
    return sample_u_many(u, x, y, config), sample_v_many(v, x, y, config)
```

이 함수들이 중요한 이유는 MAC Grid의 위치 차이를 유지하면서도 전체 격자를 한 번에 샘플링할 수 있게 해 주기 때문이다. 단순히 배열을 빠르게 처리하는 것보다 더 중요한 것은, `u`, `v`, `dye`가 서로 다른 위치에 저장된다는 물리적/수치적 구조를 깨지 않는 것이다.

## 8. 염료 이류 최적화

염료 이류의 물리적 의미는 다음과 같다.

현재 위치의 새 염료값은 그 위치에 도착한 유체 입자가 이전 시각에 가지고 있던 염료값이다.

Semi-Lagrangian 방식에서는 이것을 다음 식으로 계산한다.

```text
prev_x = x - dt * velocity_u(x, y)
prev_y = y - dt * velocity_v(x, y)
new_dye(x, y) = old_dye(prev_x, prev_y)
```

최적화된 코드는 다음과 같다.

```python
def advect_dye(state: FluidState, config: SimConfig, dt: float) -> None:
    """Semi-Lagrangian 방식으로 염료를 속도장에 따라 이동시킨다.

    각 현재 셀 중심에서 속도를 샘플링한 뒤, `x_prev = x - dt * velocity`로
    한 스텝 전 위치를 역추적한다. 새 염료값은 그 이전 위치에 있던 염료값을
    보간해서 가져온다.
    """
    # old_* 복사본을 사용해야 이번 루프에서 갱신한 새 값이 다른 셀 계산에 섞이지 않는다.
    old_dye = state.dye.copy()
    old_u = state.u.copy()
    old_v = state.v.copy()

    # 염료는 셀 중심에 있으므로 모든 셀 중심의 물리 좌표장을 만든다.
    xs = (np.arange(config.nx, dtype=np.float64) + 0.5) * config.dx
    ys = (np.arange(config.ny, dtype=np.float64) + 0.5) * config.dy
    x, y = np.meshgrid(xs, ys)

    # 각 현재 셀 중심에서 속도장을 샘플링한다.
    velocity_u, velocity_v = sample_velocity_many(old_u, old_v, x, y, config)

    # 현재 위치로 도착한 유체 입자가 이전 시각에 있었을 위치장을 한 번에 찾는다.
    prev_x = np.clip(x - dt * velocity_u, 0.0, config.width)
    prev_y = np.clip(y - dt * velocity_v, 0.0, config.height)
    state.dye_next[:, :] = sample_scalar_many(old_dye, prev_x, prev_y, config)

    # 음수 염료 농도는 물리적으로 의미가 없으므로 0 이상으로 제한한다.
    state.dye[:, :] = np.maximum(state.dye_next, 0.0)
```

### `np.meshgrid()`가 하는 일

```python
xs = (np.arange(config.nx, dtype=np.float64) + 0.5) * config.dx
ys = (np.arange(config.ny, dtype=np.float64) + 0.5) * config.dy
x, y = np.meshgrid(xs, ys)
```

`xs`는 모든 셀 중심의 x 좌표 목록이다. `ys`는 모든 셀 중심의 y 좌표 목록이다.

`np.meshgrid(xs, ys)`는 이 두 목록을 2D 좌표장으로 바꾼다.

예를 들어 `nx=4`, `ny=3`이라면 개념적으로 다음과 비슷하다.

```text
x =
[[x0, x1, x2, x3],
 [x0, x1, x2, x3],
 [x0, x1, x2, x3]]

y =
[[y0, y0, y0, y0],
 [y1, y1, y1, y1],
 [y2, y2, y2, y2]]
```

이제 `x[j, i]`, `y[j, i]`가 셀 `(i, j)`의 물리 좌표가 된다. 즉, 모든 셀의 좌표를 배열로 들고 있는 것이다.

### 왜 빨라지는가

이전에는 다음 흐름이었다.

```text
셀 1개 좌표 계산
셀 1개 속도 샘플
셀 1개 이전 위치 계산
셀 1개 염료 보간
다음 셀
```

최적화 후에는 다음 흐름이다.

```text
모든 셀 좌표장 계산
모든 셀 속도장 샘플
모든 셀 이전 위치장 계산
모든 셀 염료 보간
```

수식은 같지만 Python이 반복을 관리하지 않는다. NumPy 내부 C 루프가 큰 배열을 연속적으로 처리한다.

## 9. 속도 이류 최적화

속도장 자체도 유체와 함께 움직인다. 이것이 velocity advection이다.

속도는 한 위치에 저장되어 있지 않다.

- `u`는 세로 면 중심에 있다.
- `v`는 가로 면 중심에 있다.

따라서 `u`와 `v`를 각각 자기 위치에서 역추적해야 한다.

최적화된 코드는 다음과 같다.

```python
def advect_velocity(state: FluidState, config: SimConfig, dt: float) -> None:
    """Semi-Lagrangian 방식으로 속도장 자체를 이류시킨다.

    속도도 유체와 함께 운반되는 물리량이다. u와 v는 서로 다른 MAC 면 위치에
    저장되어 있으므로 각 성분의 저장 위치에서 따로 역추적하고 샘플링한다.
    """
    old_u = state.u.copy()
    old_v = state.v.copy()

    # u 성분은 세로 면 중심에서 정의된다. 각 u 면마다 이전 위치의 u 값을 가져온다.
    u_xs = np.arange(config.nx + 1, dtype=np.float64) * config.dx
    u_ys = (np.arange(config.ny, dtype=np.float64) + 0.5) * config.dy
    u_x, u_y = np.meshgrid(u_xs, u_ys)
    u_velocity, v_velocity = sample_velocity_many(old_u, old_v, u_x, u_y, config)
    u_prev_x = np.clip(u_x - dt * u_velocity, 0.0, config.width)
    u_prev_y = np.clip(u_y - dt * v_velocity, 0.0, config.height)
    state.u_next[:, :] = sample_u_many(old_u, u_prev_x, u_prev_y, config)

    # v 성분은 가로 면 중심에서 정의된다. 각 v 면마다 이전 위치의 v 값을 가져온다.
    v_xs = (np.arange(config.nx, dtype=np.float64) + 0.5) * config.dx
    v_ys = np.arange(config.ny + 1, dtype=np.float64) * config.dy
    v_x, v_y = np.meshgrid(v_xs, v_ys)
    u_velocity, v_velocity = sample_velocity_many(old_u, old_v, v_x, v_y, config)
    v_prev_x = np.clip(v_x - dt * u_velocity, 0.0, config.width)
    v_prev_y = np.clip(v_y - dt * v_velocity, 0.0, config.height)
    state.v_next[:, :] = sample_v_many(old_v, v_prev_x, v_prev_y, config)

    # next 버퍼에 완성된 새 속도장을 현재 상태로 복사한다.
    state.u[:, :] = state.u_next
    state.v[:, :] = state.v_next

    # 이류 보간 때문에 벽 속도가 조금 생길 수 있으므로 마지막에 경계조건을 다시 적용한다.
    apply_boundaries(state, config)
```

### u와 v를 따로 처리하는 이유

MAC Grid에서 `u`와 `v`는 배열 크기도 다르고 위치도 다르다.

```text
u.shape = (ny, nx + 1)
v.shape = (ny + 1, nx)
```

`u`는 셀의 왼쪽/오른쪽 면에 있으므로 x 좌표가 `i * dx`다.

```python
u_xs = np.arange(config.nx + 1, dtype=np.float64) * config.dx
u_ys = (np.arange(config.ny, dtype=np.float64) + 0.5) * config.dy
```

`v`는 셀의 아래/위 면에 있으므로 y 좌표가 `j * dy`다.

```python
v_xs = (np.arange(config.nx, dtype=np.float64) + 0.5) * config.dx
v_ys = np.arange(config.ny + 1, dtype=np.float64) * config.dy
```

이 차이를 무시하고 같은 좌표계를 쓰면 속도장이 반 셀씩 어긋난다. 그러면 겉보기에는 유체가 움직이더라도 실제 MAC Grid 수치해석 구조는 틀어진다.

### 왜 `old_u`, `old_v` 복사본을 쓰는가

이류는 이전 시각의 값을 읽어 새 시각의 값을 만든다.

```python
old_u = state.u.copy()
old_v = state.v.copy()
```

복사본 없이 `state.u`를 바로 읽고 쓰면, 앞에서 갱신한 새 값이 뒤쪽 셀 계산에 섞일 수 있다. 그러면 “모든 셀이 같은 이전 시간장에서 출발한다”는 시간 적분 전제가 깨진다.

## 10. 마우스 힘 주입 최적화

마우스 힘은 마우스 주변의 속도장에 외력을 더하는 과정이다.

물리적으로는 다음과 같다.

- 마우스 이동 방향이 외력 방향이 된다.
- 마우스 가까이는 힘이 강하다.
- 멀어질수록 가우시안 함수로 부드럽게 약해진다.

가우시안 가중치는 다음 식이다.

```text
weight = exp(-distance_sq / (2 * radius^2))
```

최적화된 코드는 다음과 같다.

```python
def _weight_many(distance_sq: np.ndarray, radius: float) -> np.ndarray:
    """여러 위치의 가우시안 가중치를 한 번에 계산한다."""
    return np.exp(-distance_sq / (2.0 * radius * radius))
```

```python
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
```

### boolean mask란 무엇인가

```python
u_mask = u_dist_sq <= cutoff_sq
```

`u_dist_sq`는 모든 u 면 위치와 마우스 사이의 거리 제곱이다. `u_mask`는 그중 마우스 영향 반경 안에 있는 위치만 `True`인 배열이다.

예를 들어 개념적으로 다음과 같다.

```text
u_mask =
[[False, False, False, False],
 [False, True,  True,  False],
 [False, True,  True,  False],
 [False, False, False, False]]
```

이후 다음 코드가 중요하다.

```python
state.u[u_mask] += strength * velocity[0] * _weight_many(u_dist_sq[u_mask], radius) * dt
```

이 코드는 `u_mask`가 `True`인 위치만 골라서 값을 더한다. 즉, 마우스 주변에만 힘을 넣는다. 이전에는 모든 면을 루프로 돌면서 `if dist_sq <= cutoff_sq`를 검사했다. 이제는 NumPy가 마스크로 한 번에 선택한다.

### 왜 u에는 velocity[0], v에는 velocity[1]을 넣는가

`u`는 x 방향 속도 성분이다. 따라서 마우스 이동 속도의 x 성분만 더한다.

```python
state.u[u_mask] += strength * velocity[0] * ...
```

`v`는 y 방향 속도 성분이다. 따라서 마우스 이동 속도의 y 성분만 더한다.

```python
state.v[v_mask] += strength * velocity[1] * ...
```

이렇게 해야 마우스를 오른쪽으로 움직이면 x 방향 속도가 주로 생기고, 위쪽으로 움직이면 y 방향 속도가 주로 생긴다.

## 11. 마우스 염료 주입 최적화

염료 주입도 가우시안 분포를 사용한다. 마우스 주변 셀 중심에 RGB 염료를 더한다.

최적화된 코드는 다음과 같다.

```python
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
```

### 이 부분에서 사용하는 두 가지 최적화

첫 번째는 전체 격자가 아니라 마우스 주변 작은 영역만 다룬다는 점이다.

```python
i_min = max(0, int(np.floor((pos[0] - 3.0 * radius) / config.dx - 0.5)))
i_max = min(config.nx - 1, int(np.ceil((pos[0] + 3.0 * radius) / config.dx - 0.5)))
j_min = max(0, int(np.floor((pos[1] - 3.0 * radius) / config.dy - 0.5)))
j_max = min(config.ny - 1, int(np.ceil((pos[1] + 3.0 * radius) / config.dy - 0.5)))
```

염료는 마우스 근처에만 들어간다. 그래서 모든 셀을 볼 필요가 없다. `3 * radius` 범위와 겹치는 셀만 선택한다.

두 번째는 RGB broadcasting이다.

```python
state.dye[j_min : j_max + 1, i_min : i_max + 1] += (
    rate * weights[:, :, None] * mask[:, :, None] * rgb[None, None, :] * dt
)
```

여기서 shape을 보면 이해하기 쉽다.

- `weights`: `(local_ny, local_nx)`
- `mask`: `(local_ny, local_nx)`
- `rgb`: `(3,)`
- `state.dye[...]`: `(local_ny, local_nx, 3)`

`weights[:, :, None]`는 `(local_ny, local_nx, 1)`이 된다. `rgb[None, None, :]`는 `(1, 1, 3)`이 된다.

NumPy broadcasting은 이 둘을 자동으로 `(local_ny, local_nx, 3)`으로 맞춰 계산한다. 즉, 각 셀 위치의 가중치를 RGB 세 채널에 동일하게 적용한다.

## 12. 이번 최적화에서 바꾸지 않은 것

이번 작업은 속도를 높였지만 물리 모델 자체는 바꾸지 않았다.

바꾸지 않은 것:

- Semi-Lagrangian 이류 방식
- bilinear interpolation 수식
- MAC Grid 저장 위치
- 압력 투영 방식
- Jacobi pressure solver
- 마우스 힘의 가우시안 분포
- 염료 주입 방식
- 경계조건 적용 위치

바꾼 것:

- 셀마다 Python 루프를 도는 방식
- 한 점 샘플링을 반복 호출하던 방식
- 마우스 반경 검사를 셀마다 `if`로 처리하던 방식

즉, 결과의 의미는 유지하면서 실행 방법만 더 빠르게 만든 것이다.

## 13. 왜 이 방식이 GPU로 이어지기 쉬운가

GPU로 옮기려면 계산이 보통 다음 형태여야 한다.

```text
큰 배열 A, B, C가 있다.
모든 원소에 같은 수식을 적용한다.
결과를 다른 큰 배열에 쓴다.
```

이번 최적화 후 코드는 이런 형태에 가까워졌다.

```python
velocity_u, velocity_v = sample_velocity_many(old_u, old_v, x, y, config)
prev_x = np.clip(x - dt * velocity_u, 0.0, config.width)
prev_y = np.clip(y - dt * velocity_v, 0.0, config.height)
state.dye_next[:, :] = sample_scalar_many(old_dye, prev_x, prev_y, config)
```

이런 구조는 나중에 NumPy 대신 CuPy를 쓰면 GPU 배열 연산으로 바꾸기 쉽다. 예를 들어 개념적으로는 다음 방향이 가능하다.

```python
import cupy as cp

x = cp.asarray(x)
y = cp.asarray(y)
old_dye = cp.asarray(old_dye)
```

하지만 실제 프로젝트에 GPU backend를 넣을 때는 다음을 고려해야 한다.

- Mac에서는 CUDA/CuPy가 일반적으로 바로 맞지 않는다.
- Apple Silicon에서는 PyTorch MPS, JAX Metal, 직접 Metal compute shader 같은 선택지가 있다.
- GPU로 보내고 다시 CPU로 가져오는 데이터 전송 비용이 크면 오히려 느려질 수 있다.
- Tkinter 렌더링은 CPU 이미지가 필요하므로 GPU 결과를 매 프레임 CPU로 복사해야 할 수 있다.

그래서 현재 단계에서는 NumPy 벡터화가 가장 비용 대비 효과가 큰 선택이다.

## 14. 남은 병목

이번 최적화 후에도 남을 수 있는 병목은 다음과 같다.

1. Tkinter 이미지 변환

   `_image_to_photo()`에서 NumPy 이미지를 Tkinter `PhotoImage`로 바꾸는 과정이 느릴 수 있다. 특히 PPM raw data가 실패해서 `put()` fallback으로 가면 매우 느려질 수 있다.

2. 압력 Jacobi 반복 횟수

   `pressure_iterations`가 높을수록 발산 제거 품질은 좋아지지만 계산량이 증가한다. 인터랙티브 조작에서는 120~220 사이에서 조절하는 것이 현실적이다.

3. 격자 해상도

   64x64는 매우 빠르지만 디테일이 줄어든다. 128x128은 더 선명하지만 계산량이 커진다. 2D 격자이므로 해상도를 2배로 올리면 셀 수는 4배가 된다.

## 15. 실행 추천값

부드러운 조작이 목적이면 다음 설정을 추천한다.

```bash
cd /Users/parksejun/Documents/MAC_Grid_2D_CFD
python -m macfluid.interactive --nx 64 --ny 64 --scale 8 --pressure-iterations 120 --fps 60
```

품질과 속도의 균형은 다음 설정이 좋다.

```bash
python -m macfluid.interactive --nx 96 --ny 96 --scale 6 --pressure-iterations 220 --fps 60
```

더 선명한 결과를 원하면 다음 설정을 사용할 수 있다.

```bash
python -m macfluid.interactive --nx 128 --ny 128 --scale 5 --pressure-iterations 260 --fps 60
```

다만 128x128 이상에서는 GUI 렌더링과 압력 반복 때문에 프레임이 떨어질 수 있다.

## 16. 핵심 요약

이번 최적화의 핵심은 다음 한 문장으로 요약할 수 있다.

```text
셀 하나씩 Python으로 계산하던 구조를, 좌표장과 물리량 배열 전체를 NumPy가 한 번에 계산하는 구조로 바꿨다.
```

이 방식이 빠른 이유는 다음과 같다.

- Python 함수 호출과 이중 루프 횟수가 크게 줄어든다.
- NumPy 내부 C 코드가 연속 배열을 빠르게 처리한다.
- advanced indexing으로 여러 샘플 위치를 한 번에 읽는다.
- broadcasting으로 RGB 채널과 위치별 가중치를 한 번에 결합한다.
- boolean mask로 마우스 영향권만 선택해 처리한다.

유체역학적으로는 같은 Semi-Lagrangian 이류, 같은 MAC Grid, 같은 가우시안 외력이다. 수치해석 모델은 유지하고 실행 방식을 바꾼 최적화다.

