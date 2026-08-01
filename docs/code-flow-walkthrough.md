# 2D MAC Grid CFD 코드와 유체역학 프로세스 해설

이 문서는 현재 프로젝트의 2D MAC Grid 비압축성 유체 시뮬레이터를 “코드 실행 흐름”과 “유체역학 원리”를 함께 따라가며 이해하기 위한 문서이다.

이전 문서는 파일 위치와 라인 번호를 따라가도록 작성되어 있었다. 이 문서는 그 방식 대신, 실제 핵심 코드를 문서 안에 직접 넣고 그 코드가 어떤 물리 법칙을 수치적으로 구현하는지 설명한다.

현재 프로그램의 물리 모델은 다음과 같다.

- 2차원 유동
- 균일 직교 격자
- MAC Grid
- 비압축성 유체
- 일정 밀도
- 점성 무시
- 닫힌 벽
- Semi-Lagrangian advection
- Jacobi pressure solver
- RGB dye passive scalar
- 마우스 외력과 염료 주입

## 0. 전체 문제를 한 문장으로 요약

이 프로그램은 “마우스가 유체에 힘과 염료를 넣으면, 그 속도장을 비압축성 조건에 맞게 압력으로 보정한 뒤, 그 속도장을 따라 염료가 움직이는 모습”을 계산한다.

핵심 방정식은 비압축성 Navier-Stokes 방정식의 단순화된 형태다.

```text
du/dt + (u . grad)u = -(1/rho) grad p + f
div u = 0
```

각 기호의 의미는 다음과 같다.

- `u`: 속도 벡터장이다. 2D이므로 `(u, v)` 두 성분을 가진다.
- `rho`: 유체 밀도다.
- `p`: 압력이다.
- `f`: 외력이다. 현재 프로젝트에서는 마우스 힘이 여기에 해당한다.
- `du/dt`: 시간에 따른 속도 변화다.
- `(u . grad)u`: 유체가 자기 속도에 의해 자기 자신을 운반하는 항이다. 이것이 velocity advection이다.
- `grad p`: 압력 기울기다. 높은 압력에서 낮은 압력 방향으로 유체를 밀어낸다.
- `div u = 0`: 비압축성 조건이다. 한 셀에 들어오는 유량과 나가는 유량이 같아야 한다.

현재 구현은 점성항 `nu laplacian(u)`를 포함하지 않는다. 그래서 이 프로그램은 “비점성에 가까운, 염료 시각화용 비압축성 유동”을 목표로 한다.

## 1. 한 프레임의 실제 실행 흐름

시뮬레이션 한 스텝은 다음 코드가 조립한다.

```python
def step(
    state: FluidState,
    config: SimConfig,
    dt: float,
    mouse_input: MouseInput | None = None,
) -> dict[str, float]:
    pre_projection_divergence = 0.0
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
    apply_boundaries(state, config)
    advect_velocity(state, config, dt)
    apply_boundaries(state, config)
    state.divergence[:, :] = compute_divergence(state.u, state.v, config)
    pre_projection_divergence = float(np.max(np.abs(state.divergence)))
    before, after = project(state, config, dt)
    advect_dye(state, config, dt)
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
    state.dye *= float(np.exp(-config.dye_decay * dt))
    return {
        "pre_projection_divergence": pre_projection_divergence,
        "projection_before": before,
        "projection_after": after,
    }
```

이 코드를 물리 과정으로 번역하면 다음 순서다.

1. 마우스가 눌려 있으면 속도장에 외력을 추가한다.
2. 닫힌 벽을 통과하는 속도를 0으로 만든다.
3. 속도장을 자기 자신을 따라 이류시킨다.
4. 이류 후에도 벽을 통과하는 속도를 다시 0으로 만든다.
5. 현재 속도장의 발산을 계산한다.
6. 압력 Poisson 방정식을 풀고 압력 구배를 빼서 발산을 줄인다.
7. 보정된 속도장을 따라 염료를 이류시킨다.
8. 마우스 위치에 염료를 새로 넣는다.
9. 시간이 지나며 염료가 조금 사라지도록 감쇠시킨다.
10. 디버그용으로 투영 전후 발산 값을 반환한다.

중요한 점은 “마우스 힘과 속도 이류가 끝난 뒤 압력 투영을 한다”는 것이다. 외력과 이류는 속도장을 임의로 바꾸기 때문에 일반적으로 `div u = 0`을 깨뜨린다. 압력 투영은 이 깨진 비압축성 조건을 되돌리는 단계다.

## 2. 설정값은 물리 단위와 수치 안정성을 정한다

시뮬레이터의 물리 영역, 격자 수, 밀도, 시간 간격은 설정 객체에 모인다.

```python
@dataclass(frozen=True)
class SimConfig:
    nx: int = 128
    ny: int = 128
    width: float = 1.0
    height: float = 1.0
    rho: float = 1.0
    dt: float = 1.0 / 60.0
    pressure_iterations: int = 160
    dye_decay: float = 0.12
    mouse_radius: float = 0.06
    dye_radius: float = 0.035
    mouse_strength: float = 8.0
    dye_rate: float = 3.0
    max_force_speed: float = 30.0
    max_dye_value: float = 20.0

    def __post_init__(self) -> None:
        if self.nx < 4 or self.ny < 4:
            raise ValueError("nx and ny must be at least 4")
        if self.width <= 0.0 or self.height <= 0.0:
            raise ValueError("domain dimensions must be positive")
        if self.rho <= 0.0 or self.dt <= 0.0:
            raise ValueError("rho and dt must be positive")
        if not isclose(self.dx, self.dy, rel_tol=0.0, abs_tol=1e-14):
            raise ValueError("v1 requires square cells: dx must equal dy")

    @property
    def dx(self) -> float:
        return self.width / self.nx

    @property
    def dy(self) -> float:
        return self.height / self.ny

    @property
    def h(self) -> float:
        return self.dx
```

여기서 가장 중요한 값은 `dx`, `dy`, `dt`, `rho`다.

`dx`, `dy`는 한 격자 셀의 실제 물리 길이다. 예를 들어 `width = 1.0`, `nx = 128`이면 x 방향 셀 하나의 폭은 `1 / 128`이다.

`dt`는 한 번의 시간 스텝이다. 시간이 너무 크게 뛰면 한 스텝 사이에 유체가 너무 멀리 이동해 결과가 흐릿하거나 부정확해진다. 현재는 Semi-Lagrangian 방식이라 폭발적으로 불안정해질 가능성은 낮지만, 큰 `dt`는 정확도를 떨어뜨린다.

`rho`는 밀도다. 압력 투영에서는 다음 식에 들어간다.

```text
laplacian(p) = rho / dt * div(u*)
```

같은 발산을 고쳐야 할 때 `rho`가 크면 더 큰 압력 변화가 필요하다. 같은 발산을 더 짧은 시간 `dt` 안에 고쳐야 해도 더 큰 압력 변화가 필요하다. 그래서 `rho / dt`가 압력 Poisson 방정식의 우변에 들어간다.

현재 구현은 `dx == dy`인 정사각형 셀만 허용한다. 그 이유는 압력 Poisson 방정식의 이산화가 단순해지기 때문이다.

정사각형 격자에서는 다음처럼 하나의 `h`만 쓰면 된다.

```text
p_new = (p_right + p_left + p_top + p_bottom - h^2 * rhs) / 4
```

직사각형 격자를 지원하려면 `dx^2`, `dy^2`가 따로 들어간 식으로 바꿔야 한다. 첫 구현에서는 그런 복잡도를 피하고, 물리 검증이 쉬운 정사각형 격자로 제한했다.

## 3. MAC Grid는 압력과 속도를 서로 다른 위치에 둔다

상태 배열은 다음 코드로 만들어진다.

```python
@dataclass
class FluidState:
    pressure: np.ndarray
    divergence: np.ndarray
    dye: np.ndarray
    u: np.ndarray
    v: np.ndarray
    dye_next: np.ndarray
    u_next: np.ndarray
    v_next: np.ndarray

    def validate(self, config: SimConfig) -> None:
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
    pressure = np.zeros((config.ny, config.nx), dtype=np.float64)
    divergence = np.zeros_like(pressure)
    dye = np.zeros((config.ny, config.nx, 3), dtype=np.float64)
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
```

이 프로젝트의 배열은 NumPy 이미지 관례와 비슷하게 `[j, i]` 순서다.

- `j`: y 방향 인덱스
- `i`: x 방향 인덱스

MAC Grid의 핵심은 다음 배치다.

```text
pressure[j, i]   : 셀 중심
dye[j, i]        : 셀 중심
u[j, i]          : 셀의 왼쪽/오른쪽 세로 면, x 방향 속도
v[j, i]          : 셀의 아래/위 가로 면, y 방향 속도
```

왜 속도를 셀 중심에 두지 않고 면에 둘까?

비압축성 조건은 “한 셀에 들어오는 유량과 나가는 유량의 합이 0”이라는 뜻이다. 셀의 왼쪽과 오른쪽 면에는 x 방향 유량이 있고, 아래와 위 면에는 y 방향 유량이 있다. 속도를 바로 그 면에 저장하면 발산을 매우 자연스럽게 계산할 수 있다.

한 셀을 기준으로 보면 다음과 같다.

```text
                  v_top
                   ^
                   |
        +--------------------+
        |                    |
u_left  |   pressure, dye    | u_right
        |                    |
        +--------------------+
                   |
                   ^
                v_bottom
```

발산은 아래 식이다.

```text
div u = (u_right - u_left) / dx + (v_top - v_bottom) / dy
```

이 식은 “오른쪽으로 빠져나가는 양에서 왼쪽으로 들어오는 양을 빼고, 위로 빠져나가는 양에서 아래로 들어오는 양을 뺀 것”이다. 이 값이 양수이면 셀에서 유체가 더 많이 빠져나가 부피가 줄어드는 것처럼 보인다. 음수이면 유체가 셀 안으로 더 많이 들어와 부피가 늘어나는 것처럼 보인다. 비압축성 유체에서는 둘 다 허용되지 않으므로 최종적으로 0에 가까워야 한다.

`dye_next`, `u_next`, `v_next`는 이류 결과를 임시로 저장하는 버퍼다. 이류는 “이전 시간의 값을 읽어서 새 시간의 값을 만든다.” 계산 도중 원본을 덮어쓰면 아직 계산하지 않은 셀이 이미 바뀐 이웃 값을 읽게 된다. 그래서 원본과 다음 상태를 분리한다.

## 4. 물리 좌표는 각 배열 원소의 실제 위치를 정한다

배열 인덱스는 정수지만, 유체 방정식은 물리 공간 위에서 정의된다. 그래서 각 인덱스가 실제 `x, y` 위치로 어디에 해당하는지 명확해야 한다.

```python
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
```

셀 중심은 `(i + 0.5)dx`, `(j + 0.5)dy`에 있다. 압력과 염료가 셀 중심 값이기 때문이다.

`u`는 x 방향 속도다. x 방향 속도는 셀의 왼쪽/오른쪽 세로 면을 통과하는 양을 의미하므로 x 좌표가 `i dx`처럼 셀 경계 위에 있다. 대신 y 방향으로는 셀의 중간 높이에 있으므로 `(j + 0.5)dy`다.

`v`는 y 방향 속도다. y 방향 속도는 셀의 아래/위 가로 면을 통과하는 양을 의미하므로 y 좌표가 `j dy`처럼 셀 경계 위에 있다. 대신 x 방향으로는 셀의 중간이므로 `(i + 0.5)dx`다.

화면 좌표 변환에서 y를 뒤집는 이유도 중요하다. 보통 화면 좌표는 왼쪽 위가 원점이고 y가 아래로 증가한다. 하지만 물리 좌표는 왼쪽 아래를 원점으로 두고 y가 위로 증가하는 편이 자연스럽다. 그래서 `screen_to_world()`는 다음 계산을 사용한다.

```python
y = (1.0 - sy / screen_height) * config.height
```

이 변환이 잘못되면 마우스를 위로 움직였는데 유체가 아래로 움직이는 식의 오류가 생긴다.

## 5. 보간은 격자 사이 위치의 값을 읽는 방법이다

이류를 하려면 격자점에 정확히 놓이지 않은 위치의 속도나 염료 값을 읽어야 한다. 그때 bilinear interpolation을 사용한다.

```python
def bilinear_sample_grid(field: np.ndarray, gx: float, gy: float) -> np.ndarray:
    ny, nx = field.shape[:2]
    gx = float(np.clip(gx, 0.0, max(nx - 1.0, 0.0)))
    gy = float(np.clip(gy, 0.0, max(ny - 1.0, 0.0)))
    i0 = int(np.floor(gx))
    j0 = int(np.floor(gy))
    i1 = min(i0 + 1, nx - 1)
    j1 = min(j0 + 1, ny - 1)
    tx = gx - i0
    ty = gy - j0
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

`gx`, `gy`는 물리 좌표가 아니라 배열 좌표다. 예를 들어 `gx = 10.25`, `gy = 7.5`라면 배열의 `(10, 7)`, `(11, 7)`, `(10, 8)`, `(11, 8)` 네 값을 섞어서 읽는다.

보간 가중치는 위치가 가까운 격자점일수록 크게 준다.

```text
(1 - tx)(1 - ty), tx(1 - ty), (1 - tx)ty, tx ty
```

이 방식은 선형장을 정확하게 보간한다. 염료처럼 RGB 벡터인 값도 NumPy 브로드캐스팅 덕분에 같은 함수로 처리된다.

MAC Grid에서는 `pressure/dye`, `u`, `v`가 서로 다른 위치에 있으므로 배열 좌표 변환도 다르다.

```python
def sample_scalar(field: np.ndarray, x: float, y: float, config: SimConfig) -> np.ndarray:
    gx = x / config.dx - 0.5
    gy = y / config.dy - 0.5
    return bilinear_sample_grid(field, gx, gy)


def sample_u(u: np.ndarray, x: float, y: float, config: SimConfig) -> float:
    gx = x / config.dx
    gy = y / config.dy - 0.5
    return float(bilinear_sample_grid(u, gx, gy))


def sample_v(v: np.ndarray, x: float, y: float, config: SimConfig) -> float:
    gx = x / config.dx - 0.5
    gy = y / config.dy
    return float(bilinear_sample_grid(v, gx, gy))


def sample_velocity(
    u: np.ndarray,
    v: np.ndarray,
    x: float,
    y: float,
    config: SimConfig,
) -> np.ndarray:
    return np.array([sample_u(u, x, y, config), sample_v(v, x, y, config)])
```

유체역학적으로 속도장은 연속적인 공간 함수로 생각한다.

```text
u = u(x, y)
v = v(x, y)
```

하지만 컴퓨터는 유한한 격자점의 값만 저장한다. 보간은 이산 데이터로부터 연속장처럼 값을 읽기 위한 근사다. 이 보간이 정확하지 않으면 이류 방향이 틀어지고, 염료가 이상하게 번지거나 속도장이 비물리적으로 변한다.

## 6. 마우스 힘은 운동량 방정식의 외력 항이다

마우스 입력은 외력 `f`로 들어간다. 사용자가 마우스를 오른쪽으로 움직이면, 마우스 주변 유체에 x 방향 운동량을 더한다.

```python
@dataclass(frozen=True)
class MouseInput:
    pressed: bool
    position: np.ndarray
    velocity: np.ndarray
    color: np.ndarray | None = None


def _clamped_mouse_velocity(config: SimConfig, mouse_velocity: np.ndarray) -> np.ndarray:
    velocity = np.asarray(mouse_velocity, dtype=np.float64)
    speed = float(np.linalg.norm(velocity))
    if speed > config.max_force_speed:
        velocity = velocity * (config.max_force_speed / speed)
    return velocity


def _weight(distance_sq: float, radius: float) -> float:
    return float(np.exp(-distance_sq / (2.0 * radius * radius)))
```

마우스 속도가 너무 커지면 `_clamped_mouse_velocity()`가 최대 속도를 제한한다. 이것은 물리적으로는 “너무 큰 외력을 한 프레임에 넣지 않기 위한 수치 안정장치”다. 마우스 이벤트가 튀거나 프레임 시간이 순간적으로 커지면 비정상적으로 큰 속도가 들어갈 수 있는데, 이 제한이 그 폭발을 막는다.

마우스 힘은 Gaussian 가중치로 퍼진다.

```text
weight = exp(-distance^2 / (2 radius^2))
```

마우스 위치에 가까울수록 큰 힘을 받고, 멀수록 부드럽게 작아진다. 갑자기 딱 끊기는 힘보다 부드러운 힘이 유체 시각화에서 더 자연스럽고 수치적으로도 안정적이다.

실제 힘 적용 코드는 다음과 같다.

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
    pos = np.asarray(mouse_pos, dtype=np.float64)
    velocity = _clamped_mouse_velocity(config, mouse_velocity)
    cutoff_sq = (3.0 * radius) ** 2
    for j in range(config.ny):
        for i in range(config.nx + 1):
            x, y = u_face_center_xy(config, i, j)
            dist_sq = (x - pos[0]) ** 2 + (y - pos[1]) ** 2
            if dist_sq <= cutoff_sq:
                state.u[j, i] += strength * velocity[0] * _weight(dist_sq, radius) * dt
    for j in range(config.ny + 1):
        for i in range(config.nx):
            x, y = v_face_center_xy(config, i, j)
            dist_sq = (x - pos[0]) ** 2 + (y - pos[1]) ** 2
            if dist_sq <= cutoff_sq:
                state.v[j, i] += strength * velocity[1] * _weight(dist_sq, radius) * dt
    apply_boundaries(state, config)
```

여기서 `u` 면에는 마우스 속도의 x 성분만 더하고, `v` 면에는 y 성분만 더한다. MAC Grid에서는 두 속도 성분이 서로 다른 배열에 저장되기 때문이다.

물리적으로는 다음 시간 적분을 한 것이다.

```text
u* = u + dt * f
```

마우스가 오른쪽으로 움직이면 주변 `u` 값이 증가한다. 마우스가 위로 움직이면 주변 `v` 값이 증가한다. 하지만 이 힘을 더하는 것만으로는 비압축성이 보장되지 않는다. 마우스가 특정 영역에 속도를 마구 넣으면 어떤 셀에서는 유체가 더 많이 나가거나 더 많이 들어오는 상태가 된다. 그래서 나중에 압력 투영이 반드시 필요하다.

## 7. 닫힌 벽 경계조건은 벽을 통과하는 유량을 0으로 만든다

현재 시뮬레이터는 닫힌 상자 안의 유체를 가정한다. 닫힌 벽에서는 유체가 벽을 뚫고 나갈 수 없다.

```python
def apply_boundaries(
    state_or_u: FluidState | np.ndarray,
    config: SimConfig | None = None,
    v: np.ndarray | None = None,
) -> None:
    if isinstance(state_or_u, FluidState):
        u_arr = state_or_u.u
        v_arr = state_or_u.v
    else:
        if v is None:
            raise ValueError("v is required when applying boundaries to raw arrays")
        u_arr = state_or_u
        v_arr = v
    u_arr[:, 0] = 0.0
    u_arr[:, -1] = 0.0
    v_arr[0, :] = 0.0
    v_arr[-1, :] = 0.0
```

왼쪽과 오른쪽 벽의 법선 방향은 x 방향이다. 따라서 x 방향 속도인 `u`가 벽에서 0이어야 한다.

```python
u_arr[:, 0] = 0.0
u_arr[:, -1] = 0.0
```

아래와 위 벽의 법선 방향은 y 방향이다. 따라서 y 방향 속도인 `v`가 벽에서 0이어야 한다.

```python
v_arr[0, :] = 0.0
v_arr[-1, :] = 0.0
```

이 조건은 free-slip에 가까운 최소 벽 조건이다. 벽을 따라 미끄러지는 접선 속도는 강제로 0으로 만들지 않는다. 즉 왼쪽 벽에서 위아래 방향으로 흐르는 성분까지 제거하지는 않는다.

물리적으로 이 조건은 다음을 의미한다.

```text
u . n = 0
```

여기서 `n`은 벽의 법선 벡터다. 벽을 뚫는 속도 성분이 0이므로 닫힌 용기 안의 총 유체량이 보존된다.

경계조건은 여러 번 적용된다. 외력 적용 후, 속도 이류 후, 압력 투영 후에 적용하는 이유는 각 단계가 벽 값을 다시 바꿀 수 있기 때문이다. 특히 이류는 보간으로 경계 근처 값을 가져오므로 벽을 통과하는 속도가 다시 생길 수 있다.

## 8. 속도 이류는 유체가 자기 운동량을 운반하는 과정이다

비압축성 Navier-Stokes 방정식에서 다음 항이 속도 이류다.

```text
(u . grad)u
```

이 항은 “유체가 움직이면서 자기 속도 자체를 운반한다”는 뜻이다. 강물이 빠르게 오른쪽으로 흐르면, 그 빠른 속도 패턴도 오른쪽으로 이동한다. 소용돌이가 있으면 속도 패턴이 회전하며 이동한다.

현재 구현은 Semi-Lagrangian 방법을 쓴다. 핵심 아이디어는 다음이다.

```text
현재 위치 x에 있는 값은,
이전 시간에 x - dt * velocity(x)에 있던 값에서 왔다.
```

즉 현재 위치에서 속도를 샘플링하고, 시간을 거꾸로 한 스텝 추적한 위치에서 과거 값을 읽어온다.

먼저 경계 밖으로 나간 역추적 위치를 도메인 안으로 자른다.

```python
def _clamp_world(config: SimConfig, x: float, y: float) -> tuple[float, float]:
    return (
        float(np.clip(x, 0.0, config.width)),
        float(np.clip(y, 0.0, config.height)),
    )
```

속도 이류 코드는 다음과 같다.

```python
def advect_velocity(state: FluidState, config: SimConfig, dt: float) -> None:
    old_u = state.u.copy()
    old_v = state.v.copy()
    for j in range(config.ny):
        for i in range(config.nx + 1):
            x, y = u_face_center_xy(config, i, j)
            velocity = sample_velocity(old_u, old_v, x, y, config)
            prev_x, prev_y = _clamp_world(config, x - dt * velocity[0], y - dt * velocity[1])
            state.u_next[j, i] = sample_u(old_u, prev_x, prev_y, config)
    for j in range(config.ny + 1):
        for i in range(config.nx):
            x, y = v_face_center_xy(config, i, j)
            velocity = sample_velocity(old_u, old_v, x, y, config)
            prev_x, prev_y = _clamp_world(config, x - dt * velocity[0], y - dt * velocity[1])
            state.v_next[j, i] = sample_v(old_v, prev_x, prev_y, config)
    state.u[:, :] = state.u_next
    state.v[:, :] = state.v_next
    apply_boundaries(state, config)
```

중요한 구현 포인트는 세 가지다.

첫째, `old_u`, `old_v`를 복사한다.

```python
old_u = state.u.copy()
old_v = state.v.copy()
```

이류는 모든 새 값을 같은 이전 시간장에서 가져와야 한다. 원본을 바로 덮어쓰면 계산 순서에 따라 결과가 달라진다.

둘째, `u` 값은 u 면 중심에서 계산하고, `v` 값은 v 면 중심에서 계산한다.

```python
x, y = u_face_center_xy(config, i, j)
...
x, y = v_face_center_xy(config, i, j)
```

MAC Grid에서는 `u`와 `v`가 서로 다른 위치에 있으므로 같은 좌표 공식을 쓰면 안 된다.

셋째, 역추적 위치에서 원래 성분만 샘플링한다.

```python
state.u_next[j, i] = sample_u(old_u, prev_x, prev_y, config)
state.v_next[j, i] = sample_v(old_v, prev_x, prev_y, config)
```

속도 벡터 전체는 역추적 방향을 구할 때 필요하고, 실제로 저장할 값은 각 성분 배열에서 읽는다.

Semi-Lagrangian 방식의 장점은 안정성이다. 격자보다 약간 더 멀리 역추적해도 보간으로 값을 읽어오므로 명시적 upwind 방식보다 덜 폭발한다. 단점은 수치 확산이다. 보간을 반복하면 날카로운 소용돌이와 염료 경계가 흐려진다. 그래서 고급 단계에서는 RK2 backtrace, MacCormack, BFECC 같은 개선을 붙일 수 있다.

## 9. 발산은 비압축성 위반 정도를 측정한다

비압축성 유체의 가장 중요한 조건은 다음이다.

```text
div u = 0
```

이 말은 밀도가 일정한 유체 덩어리의 부피가 변하지 않는다는 뜻이다. 물은 거의 비압축성이라서 어떤 작은 검사 부피를 잡아도 들어온 양과 나간 양이 같아야 한다. 들어온 양이 더 많으면 그 셀 안에 유체가 쌓여 밀도가 증가해야 하고, 나간 양이 더 많으면 밀도가 감소해야 한다. 하지만 비압축성 모델에서는 밀도가 변하지 않는다. 그래서 순유량은 0이어야 한다.

현재 코드의 발산 계산은 MAC Grid 구조를 그대로 이용한다.

```python
def compute_divergence(u: np.ndarray, v: np.ndarray, config: SimConfig) -> np.ndarray:
    return (u[:, 1:] - u[:, :-1]) / config.dx + (v[1:, :] - v[:-1, :]) / config.dy
```

이 코드는 각 셀에 대해 다음 식을 계산한다.

```text
div u = (u_right - u_left) / dx + (v_top - v_bottom) / dy
```

예를 들어 어떤 셀의 오른쪽 면 속도 `u_right`가 왼쪽 면 속도 `u_left`보다 크면, x 방향으로 더 많이 빠져나간다. 그러면 발산이 양수가 된다.

반대로 위쪽으로 나가는 `v_top`보다 아래쪽에서 들어오는 `v_bottom`이 크면, y 방향 발산 기여가 음수가 된다.

이 두 방향 기여를 합친 값이 셀의 전체 부피 변화율이다.

코드에서 `state.divergence`는 압력 투영 전후에 저장된다.

```python
state.divergence[:, :] = compute_divergence(state.u, state.v, config)
pre_projection_divergence = float(np.max(np.abs(state.divergence)))
```

`max(abs(divergence))`는 가장 나쁜 셀의 비압축성 위반 정도다. 이 값이 압력 투영 후 크게 줄어야 한다.

## 10. 압력은 비압축성을 회복시키는 보정장이다

많은 초심자가 압력을 “별도의 시각화 값” 정도로 생각하지만, 이 프로젝트에서 압력은 속도장을 비압축성으로 만드는 핵심 장치다.

외력과 이류가 끝난 임시 속도장을 `u*`라고 하자. 이 속도장은 일반적으로 발산이 0이 아니다.

압력 투영은 다음 형태로 새 속도를 만든다.

```text
u_new = u* - dt/rho * grad(p)
```

이 새 속도가 비압축성이 되려면 다음이 필요하다.

```text
div(u_new) = 0
```

위의 속도 보정식을 넣으면 다음이 된다.

```text
div(u* - dt/rho * grad(p)) = 0
div(u*) - dt/rho * div(grad(p)) = 0
div(u*) - dt/rho * laplacian(p) = 0
```

따라서 압력은 다음 Poisson 방정식을 만족해야 한다.

```text
laplacian(p) = rho/dt * div(u*)
```

이 식이 이 프로그램의 압력 솔버가 푸는 문제다.

## 11. 압력 Poisson 방정식은 Jacobi 반복으로 푼다

압력의 Neumann 경계조건은 다음 코드로 처리한다.

```python
def _apply_pressure_neumann(p: np.ndarray) -> None:
    p[:, 0] = p[:, 1]
    p[:, -1] = p[:, -2]
    p[0, :] = p[1, :]
    p[-1, :] = p[-2, :]
```

Neumann 조건은 경계에서 압력의 법선 방향 기울기를 0으로 둔다는 뜻이다.

```text
dp/dn = 0
```

닫힌 벽에서 이미 법선 속도를 0으로 만들었기 때문에, 압력 보정도 벽 밖으로 유체를 밀어내지 않도록 경계 압력 기울기를 0에 가깝게 둔다.

압력 솔버는 다음 코드다.

```python
def solve_pressure_jacobi(
    pressure: np.ndarray,
    divergence: np.ndarray,
    config: SimConfig,
    dt: float,
    iterations: int | None = None,
) -> None:
    count = config.pressure_iterations if iterations is None else iterations
    p_old = np.zeros_like(pressure)
    p_new = np.zeros_like(pressure)
    rhs = config.rho / dt * divergence
    h2 = config.h * config.h

    for _ in range(count):
        p_new[1:-1, 1:-1] = 0.25 * (
            p_old[1:-1, 2:]
            + p_old[1:-1, :-2]
            + p_old[2:, 1:-1]
            + p_old[:-2, 1:-1]
            - h2 * rhs[1:-1, 1:-1]
        )
        _apply_pressure_neumann(p_new)
        p_old, p_new = p_new, p_old

    pressure[:, :] = p_old
    pressure -= float(np.mean(pressure))
```

정사각형 격자에서 Laplacian은 다음처럼 근사한다.

```text
laplacian(p) =
(p_right + p_left + p_top + p_bottom - 4 p_center) / h^2
```

이 값을 Poisson 방정식에 넣는다.

```text
(p_right + p_left + p_top + p_bottom - 4 p_center) / h^2 = rhs
```

`p_center`에 대해 풀면 다음 식이 된다.

```text
p_center =
(p_right + p_left + p_top + p_bottom - h^2 rhs) / 4
```

코드의 이 부분이 바로 그 식이다.

```python
p_new[1:-1, 1:-1] = 0.25 * (
    p_old[1:-1, 2:]
    + p_old[1:-1, :-2]
    + p_old[2:, 1:-1]
    + p_old[:-2, 1:-1]
    - h2 * rhs[1:-1, 1:-1]
)
```

Jacobi 반복은 “이전 압력장 `p_old`를 기준으로 새 압력장 `p_new`를 계산하고, 이 과정을 여러 번 반복”하는 방식이다. 한 번에 정확한 해를 구하지 않고, 주변 값 평균을 계속 갱신하면서 Poisson 방정식의 해에 가까워진다.

`pressure -= mean(pressure)`도 중요하다.

```python
pressure -= float(np.mean(pressure))
```

압력 투영에서 실제로 속도에 영향을 주는 것은 압력 자체가 아니라 압력의 기울기 `grad(p)`다. 모든 압력에 같은 상수를 더해도 기울기는 변하지 않는다. 따라서 압력은 상수만큼 불확정하다. 평균을 0으로 맞추면 디버깅과 시각화가 쉬워진다.

## 12. 압력 구배는 높은 압력에서 낮은 압력 방향으로 속도를 보정한다

압력장을 구했으면 속도장에서 압력 기울기를 뺀다.

```python
def subtract_pressure_gradient(
    u: np.ndarray,
    v: np.ndarray,
    pressure: np.ndarray,
    config: SimConfig,
    dt: float,
) -> None:
    u[:, 1:-1] -= dt / config.rho * (pressure[:, 1:] - pressure[:, :-1]) / config.dx
    v[1:-1, :] -= dt / config.rho * (pressure[1:, :] - pressure[:-1, :]) / config.dy
```

이 식은 다음 연속 방정식의 이산화다.

```text
u_new = u* - dt/rho * grad(p)
```

x 방향 속도 `u`는 셀의 세로 면에 있다. 어떤 내부 u 면은 왼쪽 셀 압력과 오른쪽 셀 압력 사이에 있다. 그래서 x 방향 압력 기울기는 다음처럼 계산된다.

```text
dp/dx = (p_right - p_left) / dx
```

코드에서는 이것이 다음 부분이다.

```python
(pressure[:, 1:] - pressure[:, :-1]) / config.dx
```

만약 오른쪽 압력이 왼쪽 압력보다 높으면 `p_right - p_left`가 양수다. 그러면 `u`에서 양수를 빼므로 x 방향 속도는 왼쪽 방향으로 보정된다. 즉 높은 압력 쪽에서 낮은 압력 쪽으로 유체가 밀리는 효과가 생긴다.

y 방향 속도 `v`도 같은 원리다.

```python
(pressure[1:, :] - pressure[:-1, :]) / config.dy
```

위쪽 셀 압력이 아래쪽 셀 압력보다 높으면 위로 향하는 속도 성분이 줄어들고, 상대적으로 아래 방향으로 밀리는 효과가 난다.

압력 투영 전체 코드는 다음이다.

```python
def project(state: FluidState, config: SimConfig, dt: float) -> tuple[float, float]:
    apply_boundaries(state, config)
    state.divergence[:, :] = compute_divergence(state.u, state.v, config)
    before = float(np.max(np.abs(state.divergence)))
    solve_pressure_jacobi(state.pressure, state.divergence, config, dt)
    subtract_pressure_gradient(state.u, state.v, state.pressure, config, dt)
    apply_boundaries(state, config)
    state.divergence[:, :] = compute_divergence(state.u, state.v, config)
    after = float(np.max(np.abs(state.divergence)))
    return before, after
```

이 함수는 프로그램의 물리적 핵심이다.

1. 벽 경계조건을 먼저 만족시킨다.
2. 현재 발산을 계산한다.
3. 발산을 없애기 위한 압력장을 구한다.
4. 속도에서 압력 구배를 뺀다.
5. 벽 경계조건을 다시 적용한다.
6. 다시 발산을 계산해 얼마나 줄었는지 반환한다.

초심자에게 가장 중요한 직관은 다음이다.

발산이 양수인 셀은 유체가 너무 많이 빠져나가는 셀이다. 이 셀 주변에는 그런 빠져나감을 막는 압력장이 형성되어야 한다. 발산이 음수인 셀은 유체가 너무 많이 들어오는 셀이다. 이 경우에는 유체가 빠져나가도록 압력장이 형성되어야 한다. Poisson 방정식은 전체 격자에서 이런 압력 보정을 동시에 맞추는 과정이다.

## 13. 염료 이류는 유체 속도장을 따라 색을 운반한다

염료는 유체의 움직임을 눈으로 보기 위한 passive scalar다. passive라는 말은 염료가 속도장에는 영향을 주지 않는다는 뜻이다. 색은 물살을 따라 움직이지만, 색 자체가 물살을 바꾸지는 않는다.

염료 이류도 Semi-Lagrangian 방식이다.

```python
def advect_dye(state: FluidState, config: SimConfig, dt: float) -> None:
    old_dye = state.dye.copy()
    old_u = state.u.copy()
    old_v = state.v.copy()
    for j in range(config.ny):
        for i in range(config.nx):
            x, y = cell_center_xy(config, i, j)
            velocity = sample_velocity(old_u, old_v, x, y, config)
            prev_x, prev_y = _clamp_world(config, x - dt * velocity[0], y - dt * velocity[1])
            state.dye_next[j, i] = sample_scalar(old_dye, prev_x, prev_y, config)
    state.dye[:, :] = np.maximum(state.dye_next, 0.0)
```

염료는 셀 중심 값이므로 각 셀 중심 `(x, y)`에서 속도를 샘플링한다.

```python
x, y = cell_center_xy(config, i, j)
velocity = sample_velocity(old_u, old_v, x, y, config)
```

그 다음 현재 위치가 이전 시간에 어디에서 왔는지 거꾸로 추적한다.

```python
prev_x, prev_y = _clamp_world(config, x - dt * velocity[0], y - dt * velocity[1])
```

그리고 그 이전 위치의 염료 값을 보간해서 현재 셀에 넣는다.

```python
state.dye_next[j, i] = sample_scalar(old_dye, prev_x, prev_y, config)
```

유체역학적으로 염료는 다음 방정식을 따른다.

```text
dC/dt + u . grad(C) = 0
```

여기서 `C`는 색 농도다. 이 식은 “염료 입자를 따라가면 농도는 변하지 않는다”는 뜻이다. 단, 현재 구현은 보간 때문에 수치 확산이 생긴다. 그래서 실제로는 시간이 지날수록 염료 경계가 조금 부드러워진다.

마지막 줄은 염료가 음수가 되는 것을 막는다.

```python
state.dye[:, :] = np.maximum(state.dye_next, 0.0)
```

물리적으로 염료 농도는 음수가 될 수 없다. 보간과 수치 오차로 아주 작은 음수가 생기더라도 잘라낸다.

## 14. 마우스 염료 주입은 농도장을 새로 더하는 과정이다

마우스가 눌렸을 때 색을 넣는 코드는 다음과 같다.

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
    pos = np.asarray(mouse_pos, dtype=np.float64)
    rgb = np.asarray(color, dtype=np.float64)
    if rgb.shape != (3,):
        raise ValueError("color must have shape (3,)")
    cutoff_sq = (3.0 * radius) ** 2
    i_min = max(0, int(np.floor((pos[0] - 3.0 * radius) / config.dx - 0.5)))
    i_max = min(config.nx - 1, int(np.ceil((pos[0] + 3.0 * radius) / config.dx - 0.5)))
    j_min = max(0, int(np.floor((pos[1] - 3.0 * radius) / config.dy - 0.5)))
    j_max = min(config.ny - 1, int(np.ceil((pos[1] + 3.0 * radius) / config.dy - 0.5)))
    for j in range(j_min, j_max + 1):
        for i in range(i_min, i_max + 1):
            x, y = cell_center_xy(config, i, j)
            dist_sq = (x - pos[0]) ** 2 + (y - pos[1]) ** 2
            if dist_sq <= cutoff_sq:
                state.dye[j, i] += rate * rgb * _weight(dist_sq, radius) * dt
    np.clip(state.dye, 0.0, config.max_dye_value, out=state.dye)
```

염료 주입도 Gaussian 가중치를 쓴다. 마우스 중심에서는 많이 들어가고, 가장자리로 갈수록 적게 들어간다.

```python
state.dye[j, i] += rate * rgb * _weight(dist_sq, radius) * dt
```

이것은 농도 방정식에 source term을 추가하는 것과 같다.

```text
dC/dt + u . grad(C) = source
```

여기서 source가 마우스 염료 주입이다.

주입 인덱스 범위를 미리 좁히는 부분도 중요하다.

```python
i_min = max(0, int(np.floor((pos[0] - 3.0 * radius) / config.dx - 0.5)))
i_max = min(config.nx - 1, int(np.ceil((pos[0] + 3.0 * radius) / config.dx - 0.5)))
j_min = max(0, int(np.floor((pos[1] - 3.0 * radius) / config.dy - 0.5)))
j_max = min(config.ny - 1, int(np.ceil((pos[1] + 3.0 * radius) / config.dy - 0.5)))
```

전체 격자를 매번 돌지 않고 마우스 주변 셀만 순회한다. 유체 시뮬레이션은 프레임마다 반복되므로 이런 제한이 성능에 중요하다.

마지막 줄은 염료 농도가 너무 커져 화면이 포화되거나 부동소수점 값이 계속 커지는 것을 막는다.

```python
np.clip(state.dye, 0.0, config.max_dye_value, out=state.dye)
```

## 15. 염료 감쇠는 무한히 쌓이는 색을 막는다

한 프레임 마지막에는 염료가 조금씩 사라진다.

```python
state.dye *= float(np.exp(-config.dye_decay * dt))
```

이 식은 지수 감쇠다.

```text
C_new = C_old * exp(-decay * dt)
```

연속식으로 쓰면 다음과 같다.

```text
dC/dt = -decay * C
```

이것은 실제 물리의 확산이나 화학 반응을 엄밀하게 푼 것은 아니다. 시각화에서 염료가 무한히 쌓여 화면이 전부 하얗게 포화되는 것을 막기 위한 모델링 선택이다. 시간이 지나면 오래된 흔적이 자연스럽게 사라져 새 유동 구조가 더 잘 보인다.

## 16. 렌더링은 염료 농도를 화면 색으로 바꾼다

염료는 실수 농도장이고, 화면은 0부터 255까지의 RGB 이미지다. 렌더링 코드는 농도장을 이미지로 변환한다.

```python
def render_dye(dye: np.ndarray, exposure: float = 1.5) -> np.ndarray:
    image = 1.0 - np.exp(-exposure * np.maximum(dye, 0.0))
    image = np.clip(image, 0.0, 1.0)
    # Convert world y-up row order to conventional image top-row first.
    image = np.flipud(image)
    return (image * 255.0 + 0.5).astype(np.uint8)
```

여기서 다음 식이 tone mapping이다.

```text
display = 1 - exp(-exposure * dye)
```

농도가 낮을 때는 거의 선형처럼 증가하고, 농도가 높을 때는 1에 가까워지며 천천히 포화된다. 그래서 아주 밝은 염료가 들어와도 화면 값이 갑자기 무한정 커지지 않는다.

`np.flipud(image)`는 y축 방향을 뒤집는다. 시뮬레이션 내부에서는 y가 위로 증가하지만, 이미지 배열은 첫 번째 행이 화면의 맨 위다. 뒤집지 않으면 시뮬레이션이 위로 올라가는 것이 화면에서는 아래로 내려가는 것처럼 보인다.

PNG 저장은 표준 라이브러리만으로 처리한다.

```python
def write_png(path: str | Path, image: np.ndarray) -> None:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be uint8 RGB")
    height, width, _ = image.shape
    rows = b"".join(b"\x00" + image[j].tobytes() for j in range(height))
    payload = b"\x89PNG\r\n\x1a\n"
    payload += _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    payload += _png_chunk(b"IDAT", zlib.compress(rows, level=6))
    payload += _png_chunk(b"IEND", b"")
    Path(path).write_bytes(payload)
```

## 17. 검증 영상의 세 패널은 서로 다른 물리량을 보여준다

검증 영상은 세 개의 이미지를 가로로 붙인다.

```python
def _compose_frame(state, config: SimConfig, scale: int) -> np.ndarray:
    dye = _upscale(render_dye(state.dye, exposure=2.0), scale)
    max_div = float(np.max(np.abs(state.divergence)))
    divergence = _upscale(_normalize_signed(state.divergence, max_div), scale)
    uc, vc = cell_centered_velocity(state.u, state.v)
    speed = _upscale(_normalize_positive(np.sqrt(uc * uc + vc * vc)), scale)
    gutter = np.full((config.ny * scale, 8, 3), 18, dtype=np.uint8)
    return np.concatenate([dye, gutter, divergence, gutter, speed], axis=1)
```

왼쪽 패널은 염료다. 사용자가 주입한 RGB 농도가 속도장을 따라 어떻게 움직이는지 보여준다.

가운데 패널은 발산이다. 양수와 음수를 서로 다른 색으로 보여주며, 비압축성 조건이 얼마나 깨졌는지 확인하는 디버그 화면이다. 압력 투영이 잘 작동하면 발산은 전체적으로 작아야 한다.

오른쪽 패널은 속도 크기다. 셀 중심 속도 크기를 다음처럼 계산한다.

```python
def cell_centered_velocity(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uc = 0.5 * (u[:, 1:] + u[:, :-1])
    vc = 0.5 * (v[1:, :] + v[:-1, :])
    return uc, vc
```

MAC Grid에서는 `u`와 `v`가 면에 있으므로 화면에서 셀별 속도 크기를 보려면 셀 중심으로 평균해야 한다.

```text
u_center = (u_left + u_right) / 2
v_center = (v_bottom + v_top) / 2
speed = sqrt(u_center^2 + v_center^2)
```

검증 스크립트는 프레임마다 마우스를 움직이고 텔레메트리를 기록한다.

```python
telemetry = step(state, config, config.dt, _mouse_for_frame(t))
uc, vc = cell_centered_velocity(state.u, state.v)
writer.writerow(
    {
        "frame": frame,
        "projection_before": telemetry["projection_before"],
        "projection_after": telemetry["projection_after"],
        "max_dye": float(np.max(state.dye)),
        "max_speed": float(np.max(np.sqrt(uc * uc + vc * vc))),
    }
)
write_png(args.frames_dir / f"frame_{frame:04d}.png", _compose_frame(state, config, args.scale))
```

`projection_before`와 `projection_after`가 중요한 이유는 압력 투영이 실제로 비압축성 위반을 줄였는지 수치로 확인할 수 있기 때문이다. 보기에는 염료가 그럴듯하게 움직여도 발산이 크면 물리적으로는 압축성처럼 동작하는 잘못된 결과일 수 있다.

## 18. 압력 투영을 중심으로 전체 역학 과정을 다시 따라가기

한 스텝을 물리적으로 다시 쓰면 다음과 같다.

첫 번째 과정은 외력이다.

```text
u_force = u_old + dt * f_mouse
```

마우스가 주변 유체에 운동량을 넣는다. 이때 유체는 아직 비압축성일 필요가 없다. 외력은 특정 위치에 국소적으로 들어가므로 발산을 만들 수 있다.

두 번째 과정은 속도 이류다.

```text
u_advected(x) = u_force(x - dt * u_force(x))
```

이 단계는 유체가 자기 운동량을 운반하는 효과를 만든다. 소용돌이 모양, 흐름의 관성, 힘을 준 뒤 흐름이 이어지는 느낌이 여기서 나온다.

세 번째 과정은 발산 계산이다.

```text
div u_advected =
(u_right - u_left) / dx + (v_top - v_bottom) / dy
```

이 값은 각 셀이 부피를 보존하는지 확인하는 측정값이다. 비압축성이라면 0이어야 한다.

네 번째 과정은 압력 계산이다.

```text
laplacian(p) = rho / dt * div(u_advected)
```

이 식은 “발산을 없애려면 어떤 압력장이 필요한가?”를 묻는다.

다섯 번째 과정은 압력 구배를 이용한 속도 보정이다.

```text
u_new = u_advected - dt/rho * grad(p)
```

압력은 높은 곳에서 낮은 곳으로 유체를 밀어낸다. 발산이 양수인 곳과 음수인 곳 사이에 압력 분포가 형성되고, 그 압력 구배가 셀의 순유량을 줄이는 방향으로 속도를 바꾼다.

여섯 번째 과정은 염료 이류다.

```text
C_new(x) = C_old(x - dt * u_new(x))
```

염료는 최종 보정된 비압축성 속도장을 따라 움직인다. 그래서 색의 움직임이 “압력으로 보정된 실제 유동”을 보여준다.

일곱 번째 과정은 염료 주입과 감쇠다.

```text
C_new = C_new + dt * source_mouse
C_new = C_new * exp(-decay * dt)
```

새 색을 넣고 오래된 색을 조금 줄인다.

## 19. 왜 pressure projection이 먼저 신뢰되어야 하는가

이 프로젝트에서 가장 중요한 성공 기준은 압력 투영이다. 그 이유는 비압축성 유동의 품질이 결국 `div u = 0`에 달려 있기 때문이다.

마우스 힘, 속도 이류, 염료 이류는 모두 시각적으로 흥미로운 결과를 만들 수 있다. 그러나 압력 투영이 틀리면 다음 문제가 생긴다.

- 염료가 실제보다 부풀거나 빨려 들어간다.
- 닫힌 상자인데도 유체가 벽을 통과하는 것처럼 보인다.
- 소용돌이가 아니라 셀 단위의 압축/팽창 패턴이 생긴다.
- 마우스 힘을 강하게 주면 수치적으로 불안정해진다.
- 발산 디버그 화면에서 강한 양/음 패턴이 계속 남는다.

그래서 구현 순서에서도 `compute_divergence()`, `solve_pressure_jacobi()`, `subtract_pressure_gradient()`, `project()`를 먼저 검증하고, 그 뒤에 velocity advection과 dye interaction을 붙이는 것이 안전하다.

현재 `project()`는 다음 값들을 반환한다.

```python
return before, after
```

이 두 값은 다음 의미다.

- `before`: 압력 투영 전 최대 발산
- `after`: 압력 투영 후 최대 발산

좋은 결과라면 일반적으로 `after`가 `before`보다 작아야 한다. Jacobi 반복 횟수가 많을수록 더 줄어드는 경향이 있다. 단, 경계조건, 격자 해상도, 외력 강도, 반복 횟수에 따라 감소율은 달라진다.

## 20. 현재 구현의 한계와 다음 개선 방향

현재 구현은 학습과 검증을 위해 의도적으로 단순하다.

현재 들어간 것:

- MAC Grid
- 닫힌 벽 법선 속도 조건
- Semi-Lagrangian velocity advection
- Semi-Lagrangian dye advection
- Jacobi pressure projection
- 마우스 Gaussian force
- 마우스 Gaussian dye injection
- dye decay
- dye, divergence, speed validation visualization

아직 들어가지 않은 것:

- 점성
- 와도 보존
- 고체 장애물
- 자유표면
- 부력
- 온도장
- adaptive timestep
- multigrid pressure solver
- MacCormack/BFECC advection
- FLIP/PIC particle coupling

다음 개선을 한다면 가장 자연스러운 순서는 다음이다.

1. 고정 `dt` 대신 CFL 기반 adaptive timestep을 넣는다.
2. Euler backtrace를 RK2 backtrace로 바꿔 이류 정확도를 높인다.
3. Jacobi solver를 Gauss-Seidel, Conjugate Gradient, 또는 multigrid로 개선한다.
4. 염료 이류를 MacCormack/BFECC로 바꿔 수치 확산을 줄인다.
5. vorticity confinement를 추가해 사라지는 작은 소용돌이를 보강한다.
6. no-slip 벽이나 내부 장애물을 추가한다.

하지만 이 모든 개선보다 먼저 유지해야 하는 기준은 하나다.

```text
압력 투영 후 발산이 충분히 작아야 한다.
```

비압축성 CFD에서 이 기준이 흔들리면 시각적으로 그럴듯해 보여도 물리적으로는 잘못된 시뮬레이션이 된다.

## 21. 처음 공부하는 사람을 위한 읽는 순서

처음부터 모든 코드를 동시에 이해하려고 하면 어렵다. 다음 순서로 읽으면 좋다.

1. `SimConfig`를 읽고 격자 크기, 시간 간격, 밀도가 무엇인지 이해한다.
2. `FluidState`를 읽고 `pressure`, `dye`, `u`, `v`의 shape가 왜 다른지 이해한다.
3. 좌표 함수에서 셀 중심, u 면, v 면의 실제 위치를 이해한다.
4. `compute_divergence()`를 손으로 작은 2x2 격자에 적용해 본다.
5. `solve_pressure_jacobi()`의 식이 Poisson 방정식에서 어떻게 나왔는지 따라간다.
6. `subtract_pressure_gradient()`가 높은 압력에서 낮은 압력으로 속도를 바꾸는 것을 이해한다.
7. `project()`가 `div u = 0`을 회복시키는 구조를 이해한다.
8. 그 다음에 `advect_velocity()`와 `advect_dye()`를 읽는다.
9. 마지막으로 마우스 힘, 염료 주입, 렌더링을 읽는다.

핵심은 염료부터 보지 않는 것이다. 염료는 결과를 보기 위한 화면이고, 실제 유체역학의 중심은 속도장, 발산, 압력 투영이다.
