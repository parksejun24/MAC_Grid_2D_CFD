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
    state: FluidState,  # 현재 프레임의 압력/속도/염료 배열 묶음
    config: SimConfig,  # 격자 크기, 시간 간격, 밀도, 마우스 세기 같은 설정값
    dt: float,  # 이번 step에서 전진할 물리 시간
    mouse_input: MouseInput | None = None,  # 마우스가 누른 힘/염료 입력. 없으면 자연 진화만 계산
) -> dict[str, float]:
    # 압력 투영 전 발산을 디버그용으로 기록한다.
    pre_projection_divergence = 0.0

    # 1. 마우스를 누르고 있으면 주변 속도 면에 외력을 더한다.
    if mouse_input is not None and mouse_input.pressed:
        apply_mouse_force(
            state,
            config,
            mouse_input.position,      # 물리 좌표계의 마우스 위치 [x, y]
            mouse_input.velocity,      # 마우스 이동 속도 [vx, vy]
            config.mouse_radius,       # 힘이 퍼지는 반경
            config.mouse_strength,     # 속도장에 더해지는 힘의 세기
            dt,
        )

    # 2. 외력이 벽을 뚫는 속도를 만들 수 있으므로 닫힌 벽 경계조건을 적용한다.
    apply_boundaries(state, config)

    # 3. 속도장이 자기 자신을 따라 이동하도록 Semi-Lagrangian 이류를 수행한다.
    advect_velocity(state, config, dt)

    # 4. 이류 보간 뒤 경계 속도가 흔들릴 수 있으므로 다시 벽 조건을 맞춘다.
    apply_boundaries(state, config)

    # 5. 현재 속도장이 얼마나 비압축성 조건에서 벗어났는지 발산으로 측정한다.
    state.divergence[:, :] = compute_divergence(state.u, state.v, config)
    pre_projection_divergence = float(np.max(np.abs(state.divergence)))

    # 6. 압력장을 풀고 압력 구배를 빼서 div(u)=0에 가까운 속도장으로 투영한다.
    before, after = project(state, config, dt)

    # 7. 보정된 속도장을 따라 염료를 이동시킨다.
    advect_dye(state, config, dt)

    # 8. 마우스를 누르고 있으면 현재 위치에 새 염료를 넣는다.
    if mouse_input is not None and mouse_input.pressed:
        inject_mouse_dye(
            state,
            config,
            mouse_input.position,
            # 사용자가 색을 지정하지 않으면 청록색 기본 염료를 넣는다.
            mouse_input.color if mouse_input.color is not None else np.array([0.1, 0.7, 1.0]),
            config.dye_radius,  # 염료가 퍼지는 반경
            config.dye_rate,    # 단위 시간당 염료 주입량
            dt,
        )

    # 9. 염료가 영원히 남지 않도록 지수 감쇠를 적용한다.
    state.dye *= float(np.exp(-config.dye_decay * dt))

    # 검증/영상 기록에서 압력 투영 효과를 확인할 수 있도록 telemetry를 반환한다.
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
    # nx, ny: x/y 방향 셀 개수. 압력/염료/발산 배열은 이 크기를 갖는다.
    nx: int = 128
    ny: int = 128

    # width, height: 시뮬레이션 박스의 실제 물리 크기.
    width: float = 1.0
    height: float = 1.0

    # rho: 유체 밀도. 압력 Poisson 방정식의 우변 rho / dt * div(u)에 들어간다.
    rho: float = 1.0

    # dt: 기본 시간 간격. 한 번의 step()이 물리 시간을 얼마나 전진시키는지 의미한다.
    dt: float = 1.0 / 60.0

    # pressure_iterations: Jacobi 압력 반복 횟수. 클수록 발산 제거가 강해지지만 느려진다.
    pressure_iterations: int = 160

    # dye_decay: 염료가 시간에 따라 희미해지는 감쇠율이다.
    dye_decay: float = 0.12

    # mouse_radius/dye_radius: 마우스 힘과 염료 주입이 퍼지는 가우시안 반경이다.
    mouse_radius: float = 0.06
    dye_radius: float = 0.035

    # mouse_strength/dye_rate: 마우스가 속도장과 염료장에 주는 영향의 세기다.
    mouse_strength: float = 8.0
    dye_rate: float = 3.0

    # max_force_speed: 너무 빠른 마우스 이동이 과한 힘을 만들지 않도록 제한한다.
    max_force_speed: float = 30.0

    # max_dye_value: 염료 누적값이 무한히 커져 렌더링이 포화되는 것을 막는 상한이다.
    max_dye_value: float = 20.0

    def __post_init__(self) -> None:
        # 설정값이 수치해석 전제와 맞는지 시작 시점에 검증한다.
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
        # x 방향 셀 하나의 물리적 폭.
        return self.width / self.nx

    @property
    def dy(self) -> float:
        # y 방향 셀 하나의 물리적 높이.
        return self.height / self.ny

    @property
    def h(self) -> float:
        # 현재 구현은 정사각형 격자만 허용하므로 h는 dx와 같다.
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
        # MAC Grid 배열 크기가 설정값과 일치하는지 확인한다.
        # u는 좌우 면 때문에 nx+1, v는 아래/위 면 때문에 ny+1 크기를 갖는다.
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
    # 압력/발산/염료는 셀 중심에 있으므로 x,y 모두 반 셀만큼 이동한다.
    return (i + 0.5) * config.dx, (j + 0.5) * config.dy


def u_face_center_xy(config: SimConfig, i: int, j: int) -> tuple[float, float]:
    # u는 x 방향 속도이고 세로 면에 있으므로 x는 셀 경계 i*dx에 놓인다.
    return i * config.dx, (j + 0.5) * config.dy


def v_face_center_xy(config: SimConfig, i: int, j: int) -> tuple[float, float]:
    # v는 y 방향 속도이고 가로 면에 있으므로 y는 셀 경계 j*dy에 놓인다.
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

    # 화면 밖 마우스 입력은 시뮬레이션 영역 가장자리로 제한한다.
    sx = min(max(mouse_x, 0.0), float(screen_width))
    sy = min(max(mouse_y, 0.0), float(screen_height))

    # 화면 x는 오른쪽 증가, 물리 x도 오른쪽 증가라서 비례 변환만 한다.
    x = sx / screen_width * config.width

    # 화면 y는 아래로 증가하지만 물리 y는 위로 증가하므로 1.0 - 비율로 뒤집는다.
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
    # field는 [j, i] 순서다. ny는 y 방향 셀 수, nx는 x 방향 셀 수다.
    ny, nx = field.shape[:2]

    # 샘플 위치가 영역 밖으로 나가면 가장자리 값으로 고정한다.
    gx = float(np.clip(gx, 0.0, max(nx - 1.0, 0.0)))
    gy = float(np.clip(gy, 0.0, max(ny - 1.0, 0.0)))

    # i0/j0는 왼쪽 아래 기준 격자점, i1/j1는 오른쪽 위 이웃 격자점이다.
    i0 = int(np.floor(gx))
    j0 = int(np.floor(gy))
    i1 = min(i0 + 1, nx - 1)
    j1 = min(j0 + 1, ny - 1)

    # tx/ty는 두 격자점 사이에서 얼마나 이동했는지 나타내는 0~1 보간 비율이다.
    tx = gx - i0
    ty = gy - j0

    # NumPy는 [j, i] 순서로 접근하므로 y 인덱스가 먼저 온다.
    a = field[j0, i0]
    b = field[j0, i1]
    c = field[j1, i0]
    d = field[j1, i1]

    # 네 이웃 값을 거리 기반 가중 평균한다. field가 RGB여도 같은 식으로 보간된다.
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
    # 셀 중심 scalar는 x=(i+0.5)dx, y=(j+0.5)dy에 있으므로 0.5를 뺀다.
    gx = x / config.dx - 0.5
    gy = y / config.dy - 0.5
    return bilinear_sample_grid(field, gx, gy)


def sample_u(u: np.ndarray, x: float, y: float, config: SimConfig) -> float:
    # u는 x=i*dx, y=(j+0.5)dy 위치에 있으므로 x에는 0.5 오프셋이 없다.
    gx = x / config.dx
    gy = y / config.dy - 0.5
    return float(bilinear_sample_grid(u, gx, gy))


def sample_v(v: np.ndarray, x: float, y: float, config: SimConfig) -> float:
    # v는 x=(i+0.5)dx, y=j*dy 위치에 있으므로 y에는 0.5 오프셋이 없다.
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
    # 같은 물리 위치에서 u 성분과 v 성분을 각각 샘플링해 2D 속도 벡터를 만든다.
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
    # pressed: True일 때만 힘과 염료가 실제로 주입된다.
    pressed: bool

    # position: 시뮬레이션 물리 좌표계의 마우스 위치 [x, y].
    position: np.ndarray

    # velocity: 마우스 이동 속도 [vx, vy]. 힘의 방향과 크기를 정한다.
    velocity: np.ndarray

    # color: 주입할 RGB 염료 색. None이면 기본색을 사용한다.
    color: np.ndarray | None = None


def _clamped_mouse_velocity(config: SimConfig, mouse_velocity: np.ndarray) -> np.ndarray:
    # 마우스 속도를 float 배열로 통일한다.
    velocity = np.asarray(mouse_velocity, dtype=np.float64)
    speed = float(np.linalg.norm(velocity))
    if speed > config.max_force_speed:
        # 방향은 유지하고 크기만 max_force_speed로 줄인다.
        velocity = velocity * (config.max_force_speed / speed)
    return velocity


def _weight(distance_sq: float, radius: float) -> float:
    # distance_sq가 커질수록 0에 가까워지는 가우시안 가중치다.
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
    state: FluidState,        # 수정할 유체 상태
    config: SimConfig,        # 격자 간격과 제한값
    mouse_pos: np.ndarray,    # 마우스 위치 [x, y]
    mouse_velocity: np.ndarray,  # 마우스 이동 속도 [vx, vy]
    radius: float,            # 힘이 퍼지는 가우시안 반경
    strength: float,          # 외력 세기
    dt: float,                # 시간 간격
) -> None:
    pos = np.asarray(mouse_pos, dtype=np.float64)
    velocity = _clamped_mouse_velocity(config, mouse_velocity)

    # 3 sigma 밖의 가우시안 값은 매우 작으므로 계산을 생략한다.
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

    # 외력이 벽을 뚫는 속도를 만들 수 있으므로 즉시 경계조건을 적용한다.
    apply_boundaries(state, config)
```

여기서 `u` 면에는 마우스 속도의 x 성분만 더하고, `v` 면에는 y 성분만 더한다. MAC Grid에서는 두 속도 성분이 서로 다른 배열에 저장되기 때문이다. 현재 코드는 모든 면 좌표장을 `np.meshgrid()`로 만들고, 영향 반경 안의 면만 boolean mask로 골라 한 번에 갱신한다.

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
    # FluidState 전체 또는 테스트용 raw u/v 배열 쌍을 모두 받을 수 있다.
    if isinstance(state_or_u, FluidState):
        u_arr = state_or_u.u
        v_arr = state_or_u.v
    else:
        if v is None:
            raise ValueError("v is required when applying boundaries to raw arrays")
        u_arr = state_or_u
        v_arr = v

    # 왼쪽/오른쪽 벽에서는 x 방향 속도 u가 법선 속도이므로 0으로 둔다.
    u_arr[:, 0] = 0.0
    u_arr[:, -1] = 0.0

    # 아래/위 벽에서는 y 방향 속도 v가 법선 속도이므로 0으로 둔다.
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

또한 현재 구현은 벽에서 속도를 시각적으로 반사시키는 모델이 아니다. 벽 근처 염료나 속도를 “튕겨 보내는” 반사 조건보다, 비압축성 MAC solver의 기본 검증을 우선하기 위해 벽을 통과하는 법선 유량만 0으로 만든다. 따라서 벽의 핵심 역할은 `u . n = 0`을 유지해 닫힌 용기 안의 총 유체량이 새거나 들어오지 않게 하는 것이다.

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
def _clamp_world_positions(values: np.ndarray, upper: float) -> np.ndarray:
    # 역추적한 위치가 시뮬레이션 박스 밖으로 나가면 가장자리로 제한한다.
    return np.clip(values, 0.0, upper)
```

속도 이류 코드는 다음과 같다.

```python
def advect_velocity(state: FluidState, config: SimConfig, dt: float) -> None:
    # old_u/old_v는 이전 시간 속도장이다. 새 값을 계산하는 동안 원본이 바뀌면 안 된다.
    old_u = state.u.copy()
    old_v = state.v.copy()

    # u 성분은 세로 면 중심에 저장된다. 모든 u 면의 좌표장을 한 번에 만든다.
    u_xs = np.arange(config.nx + 1, dtype=np.float64) * config.dx
    u_ys = (np.arange(config.ny, dtype=np.float64) + 0.5) * config.dy
    u_x, u_y = np.meshgrid(u_xs, u_ys)
    u_velocity, v_velocity = sample_velocity_many(old_u, old_v, u_x, u_y, config)
    u_prev_x = _clamp_world_positions(u_x - dt * u_velocity, config.width)
    u_prev_y = _clamp_world_positions(u_y - dt * v_velocity, config.height)
    state.u_next[:, :] = sample_u_many(old_u, u_prev_x, u_prev_y, config)

    # v 성분은 가로 면 중심에 저장된다. 모든 v 면의 좌표장을 한 번에 만든다.
    v_xs = (np.arange(config.nx, dtype=np.float64) + 0.5) * config.dx
    v_ys = np.arange(config.ny + 1, dtype=np.float64) * config.dy
    v_x, v_y = np.meshgrid(v_xs, v_ys)
    u_velocity, v_velocity = sample_velocity_many(old_u, old_v, v_x, v_y, config)
    v_prev_x = _clamp_world_positions(v_x - dt * u_velocity, config.width)
    v_prev_y = _clamp_world_positions(v_y - dt * v_velocity, config.height)
    state.v_next[:, :] = sample_v_many(old_v, v_prev_x, v_prev_y, config)

    # next 버퍼에 완성한 속도장을 현재 상태로 복사한다.
    state.u[:, :] = state.u_next
    state.v[:, :] = state.v_next

    # 이류 보간 때문에 벽 속도가 다시 생길 수 있으므로 경계조건을 재적용한다.
    apply_boundaries(state, config)
```

중요한 구현 포인트는 세 가지다.

첫째, `old_u`, `old_v`를 복사한다.

```python
old_u = state.u.copy()
old_v = state.v.copy()
```

이류는 모든 새 값을 같은 이전 시간장에서 가져와야 한다. 원본을 바로 덮어쓰면 계산 순서에 따라 결과가 달라진다.

둘째, `u` 값은 u 면 중심 좌표장에서 계산하고, `v` 값은 v 면 중심 좌표장에서 계산한다.

```python
u_x, u_y = np.meshgrid(u_xs, u_ys)
v_x, v_y = np.meshgrid(v_xs, v_ys)
```

MAC Grid에서는 `u`와 `v`가 서로 다른 위치에 있으므로 같은 좌표 공식을 쓰면 안 된다. 현재 구현은 이 좌표장을 배열 전체로 만들어 Python 반복문 없이 한 번에 처리한다.

셋째, 역추적 위치에서 원래 성분만 샘플링한다.

```python
state.u_next[:, :] = sample_u_many(old_u, u_prev_x, u_prev_y, config)
state.v_next[:, :] = sample_v_many(old_v, v_prev_x, v_prev_y, config)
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
    # 오른쪽 u 면 - 왼쪽 u 면을 dx로 나누면 du/dx 근사값이다.
    # 위쪽 v 면 - 아래쪽 v 면을 dy로 나누면 dv/dy 근사값이다.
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
# abs는 양/음 발산을 모두 위반 크기로 보기 위해 사용한다.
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

초기 구현에서는 내부 셀만 Jacobi로 풀고, 경계 압력은 내부 이웃 값을 복사하는 방식이었다. 그 방식은 내부 유동 테스트에서는 잘 보일 수 있지만, 벽 근처에 강한 마우스 힘이 들어가면 경계 인접 셀의 발산이 충분히 줄지 않는 문제가 있었다.

현재 구현은 닫힌 용기 조건을 더 일관되게 유지하기 위해 압력 경계 셀도 직접 Poisson 방정식에 포함한다. 벽 바깥에는 유체 셀이 없으므로, 각 압력 셀은 “실제로 존재하는 내부 이웃”만 사용한다.

```python
def _pressure_neighbor_count(shape: tuple[int, int]) -> np.ndarray:
    """각 압력 셀이 실제로 맞닿은 이웃 셀 개수를 계산한다.

    닫힌 벽 바깥에는 실제 유체 셀이 없으므로 압력 Poisson 방정식에서
    도메인 내부 이웃만 사용한다. 내부 셀은 이웃이 4개, 모서리가 아닌 경계 셀은
    3개, 코너 셀은 2개다. 이렇게 경계 셀도 직접 풀어야 벽 근처 발산까지
    압력 투영이 보정할 수 있다.
    """
    ny, nx = shape
    count = np.full((ny, nx), 4.0, dtype=np.float64)
    count[:, 0] -= 1.0
    count[:, -1] -= 1.0
    count[0, :] -= 1.0
    count[-1, :] -= 1.0
    return count
```

이 함수가 만드는 값은 다음 의미를 가진다.

```text
내부 셀: 이웃 4개
변 경계 셀: 이웃 3개
코너 셀: 이웃 2개
```

닫힌 벽 바깥에 ghost pressure를 두고 단순 복사하는 대신, 현재 코드는 “벽 바깥으로는 압력 연결이 없다”고 보고 내부에 존재하는 이웃만 평균한다. 이것은 finite-volume 관점에 더 가깝다. 한 셀의 발산은 셀 경계의 유량 불균형이므로, 경계 셀 역시 압력 방정식의 일부로 풀어야 닫힌 용기 전체에서 `div u = 0`을 더 잘 만족한다.

압력 솔버는 다음 코드다.

```python
def solve_pressure_jacobi(
    pressure: np.ndarray,
    divergence: np.ndarray,
    config: SimConfig,
    dt: float,
    iterations: int | None = None,
) -> None:
    # iterations가 지정되지 않으면 config의 기본 Jacobi 반복 횟수를 사용한다.
    count = config.pressure_iterations if iterations is None else iterations

    # p_old는 이전 반복 압력, p_new는 이번 반복에서 계산되는 새 압력이다.
    # 입력 pressure를 초기 추정값으로 쓰지 않고 매 투영마다 0에서 시작해 예측 가능성을 높인다.
    p_old = np.zeros_like(pressure)
    p_new = np.zeros_like(pressure)

    # rhs는 Poisson 방정식의 우변이다. 발산이 큰 셀일수록 더 큰 압력 보정이 필요하다.
    rhs = config.rho / dt * divergence
    h2 = config.h * config.h

    neighbor_count = _pressure_neighbor_count(pressure.shape)

    for _ in range(count):
        # 모든 셀의 실제 내부 이웃 압력 합을 만든다.
        # 경계 바깥 ghost pressure를 복사하지 않고, 존재하는 유체 셀 이웃만 더한다.
        neighbor_sum = np.zeros_like(pressure)
        neighbor_sum[:, :-1] += p_old[:, 1:]
        neighbor_sum[:, 1:] += p_old[:, :-1]
        neighbor_sum[:-1, :] += p_old[1:, :]
        neighbor_sum[1:, :] += p_old[:-1, :]

        # 내부 셀은 4개 이웃 평균, 경계 셀은 2~3개 이웃 평균으로 Jacobi update를 한다.
        # 이 finite-volume 형태는 벽 근처 셀의 발산도 압력 방정식에 직접 반영한다.
        p_new[:, :] = (neighbor_sum - h2 * rhs) / neighbor_count

        # 복사 대신 참조를 교환해 다음 반복에서 새 압력을 old로 사용한다.
        p_old, p_new = p_new, p_old

    # 최종 반복 결과를 호출자가 넘긴 pressure 배열에 복사한다.
    pressure[:, :] = p_old

    # 압력은 상수만큼 불확정하므로 평균을 0으로 맞춰 디버깅과 시각화를 쉽게 한다.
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

내부 셀은 이 식을 그대로 쓴다. 경계 셀은 벽 바깥 이웃이 없으므로 분모가 4가 아니라 실제 이웃 수가 된다.

```text
내부 셀:
p_center = (neighbor_sum - h^2 rhs) / 4

변 경계 셀:
p_center = (neighbor_sum - h^2 rhs) / 3

코너 셀:
p_center = (neighbor_sum - h^2 rhs) / 2
```

코드에서는 이 세 경우를 따로 `if`로 나누지 않고 `neighbor_count` 배열로 한 번에 처리한다.

```python
p_new[:, :] = (neighbor_sum - h2 * rhs) / neighbor_count
```

Jacobi 반복은 “이전 압력장 `p_old`를 기준으로 새 압력장 `p_new`를 계산하고, 이 과정을 여러 번 반복”하는 방식이다. 한 번에 정확한 해를 구하지 않고, 주변 값 평균을 계속 갱신하면서 Poisson 방정식의 해에 가까워진다. 반복 횟수가 많을수록 발산은 더 줄지만 계산은 느려진다.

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
    # u는 내부 세로 면마다 오른쪽 셀 압력 - 왼쪽 셀 압력으로 dp/dx를 계산한다.
    u[:, 1:-1] -= dt / config.rho * (pressure[:, 1:] - pressure[:, :-1]) / config.dx

    # v는 내부 가로 면마다 위쪽 셀 압력 - 아래쪽 셀 압력으로 dp/dy를 계산한다.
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
    # 투영 입력 속도장이 닫힌 벽 조건을 만족하게 만든다.
    apply_boundaries(state, config)

    # 현재 속도장의 발산을 계산한다. 이 값이 압력 Poisson 방정식의 입력이다.
    state.divergence[:, :] = compute_divergence(state.u, state.v, config)
    before = float(np.max(np.abs(state.divergence)))

    # 발산을 제거하는 데 필요한 압력장을 푼다.
    solve_pressure_jacobi(state.pressure, state.divergence, config, dt)

    # 압력 구배를 속도에서 빼 비압축성 속도장으로 보정한다.
    subtract_pressure_gradient(state.u, state.v, state.pressure, config, dt)

    # 압력 보정 뒤 벽 경계를 다시 고정한다.
    apply_boundaries(state, config)

    # 투영 후 발산을 다시 계산해 보정 효과를 수치로 확인한다.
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
    # old_* 복사본은 이전 시간 상태다. 모든 새 염료값은 같은 이전 상태에서 읽어야 한다.
    old_dye = state.dye.copy()
    old_u = state.u.copy()
    old_v = state.v.copy()

    # 염료는 셀 중심에 저장되므로 모든 셀 중심 좌표장을 만든다.
    xs = (np.arange(config.nx, dtype=np.float64) + 0.5) * config.dx
    ys = (np.arange(config.ny, dtype=np.float64) + 0.5) * config.dy
    x, y = np.meshgrid(xs, ys)

    # 현재 셀 중심 전체에서 속도 벡터장을 샘플링한다.
    velocity_u, velocity_v = sample_velocity_many(old_u, old_v, x, y, config)

    # 현재 위치에 도착한 염료가 이전 시간에 있었던 위치를 역추적한다.
    prev_x = _clamp_world_positions(x - dt * velocity_u, config.width)
    prev_y = _clamp_world_positions(y - dt * velocity_v, config.height)

    # 이전 위치의 염료를 보간해서 현재 셀들의 새 염료값으로 가져온다.
    state.dye_next[:, :] = sample_scalar_many(old_dye, prev_x, prev_y, config)

    # 염료 농도는 음수가 될 수 없으므로 0 이상으로 제한한다.
    state.dye[:, :] = np.maximum(state.dye_next, 0.0)
```

염료는 셀 중심 값이므로 모든 셀 중심 `(x, y)` 좌표장에서 속도를 샘플링한다.

```python
x, y = np.meshgrid(xs, ys)
velocity_u, velocity_v = sample_velocity_many(old_u, old_v, x, y, config)
```

그 다음 현재 위치가 이전 시간에 어디에서 왔는지 거꾸로 추적한다.

```python
prev_x = _clamp_world_positions(x - dt * velocity_u, config.width)
prev_y = _clamp_world_positions(y - dt * velocity_v, config.height)
```

그리고 그 이전 위치의 염료 값을 보간해서 현재 셀에 넣는다.

```python
state.dye_next[:, :] = sample_scalar_many(old_dye, prev_x, prev_y, config)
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
    state: FluidState,      # 염료장을 수정할 유체 상태
    config: SimConfig,      # 격자 간격과 염료 상한 설정
    mouse_pos: np.ndarray,  # 마우스 위치 [x, y]
    color: np.ndarray,      # 주입할 RGB 색상 [r, g, b]
    radius: float,          # 염료가 퍼지는 가우시안 반경
    rate: float,            # 단위 시간당 염료 주입량
    dt: float,              # 시간 간격
) -> None:
    pos = np.asarray(mouse_pos, dtype=np.float64)
    rgb = np.asarray(color, dtype=np.float64)
    if rgb.shape != (3,):
        raise ValueError("color must have shape (3,)")

    # 3 sigma 밖은 영향이 작으므로 계산 범위에서 제외한다.
    cutoff_sq = (3.0 * radius) ** 2

    # 염료는 셀 중심에 있으므로 물리 좌표를 셀 중심 기준 배열 좌표로 바꾸기 위해 0.5를 뺀다.
    i_min = max(0, int(np.floor((pos[0] - 3.0 * radius) / config.dx - 0.5)))
    i_max = min(config.nx - 1, int(np.ceil((pos[0] + 3.0 * radius) / config.dx - 0.5)))
    j_min = max(0, int(np.floor((pos[1] - 3.0 * radius) / config.dy - 0.5)))
    j_max = min(config.ny - 1, int(np.ceil((pos[1] + 3.0 * radius) / config.dy - 0.5)))

    # 마우스 주변의 좁은 영역에 대해서만 셀 중심 좌표장을 만든다.
    xs = (np.arange(i_min, i_max + 1, dtype=np.float64) + 0.5) * config.dx
    ys = (np.arange(j_min, j_max + 1, dtype=np.float64) + 0.5) * config.dy
    x, y = np.meshgrid(xs, ys)

    # 거리장, 영향 마스크, 가중치를 한 번에 계산해 RGB 염료를 더한다.
    dist_sq = (x - pos[0]) ** 2 + (y - pos[1]) ** 2
    mask = dist_sq <= cutoff_sq
    weights = _weight_many(dist_sq, radius)
    state.dye[j_min : j_max + 1, i_min : i_max + 1] += (
        rate * weights[:, :, None] * mask[:, :, None] * rgb[None, None, :] * dt
    )

    # 염료가 너무 커져 렌더링이 포화되거나 수치값이 계속 커지는 것을 막는다.
    np.clip(state.dye, 0.0, config.max_dye_value, out=state.dye)
```

염료 주입도 Gaussian 가중치를 쓴다. 마우스 중심에서는 많이 들어가고, 가장자리로 갈수록 적게 들어간다.

```python
state.dye[j_min : j_max + 1, i_min : i_max + 1] += (
    rate * weights[:, :, None] * mask[:, :, None] * rgb[None, None, :] * dt
)
# rate는 주입 속도, rgb는 색, weights는 거리 감쇠, dt는 이번 프레임 시간이다.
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

전체 격자를 매번 계산하지 않고 마우스 주변 셀만 다룬다. 유체 시뮬레이션은 프레임마다 반복되므로 이런 제한이 성능에 중요하다. 현재 구현은 좁힌 영역 안에서도 Python 이중 루프 대신 NumPy broadcasting을 사용해 RGB 채널까지 한 번에 더한다.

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
    # 음수 농도는 표시하지 않고, 노출 기반 tone mapping으로 큰 값을 부드럽게 압축한다.
    image = 1.0 - np.exp(-exposure * np.maximum(dye, 0.0))
    image = np.clip(image, 0.0, 1.0)

    # 시뮬레이션은 y가 위로 증가하지만 이미지는 첫 행이 화면 위쪽이므로 위아래를 뒤집는다.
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
    # 이 함수는 uint8 RGB 이미지 배열만 저장하도록 입력을 검증한다.
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be uint8 RGB")
    height, width, _ = image.shape

    # 각 PNG scanline 앞의 b"\x00"은 PNG 필터를 쓰지 않는다는 뜻이다.
    rows = b"".join(b"\x00" + image[j].tobytes() for j in range(height))
    payload = b"\x89PNG\r\n\x1a\n"

    # IHDR은 이미지 크기와 색 형식, IDAT는 압축된 픽셀 데이터, IEND는 파일 끝이다.
    payload += _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    payload += _png_chunk(b"IDAT", zlib.compress(rows, level=6))
    payload += _png_chunk(b"IEND", b"")
    Path(path).write_bytes(payload)
```

## 17. 검증 영상의 세 패널은 서로 다른 물리량을 보여준다

검증 영상은 세 개의 이미지를 가로로 붙인다.

```python
def _compose_frame(state, config: SimConfig, scale: int) -> np.ndarray:
    # 왼쪽 패널: 염료 농도를 tone-mapped RGB 이미지로 표시한다.
    dye = _upscale(render_dye(state.dye, exposure=2.0), scale)

    # 가운데 패널: 발산을 양/음 부호가 보이는 색상 이미지로 표시한다.
    max_div = float(np.max(np.abs(state.divergence)))
    divergence = _upscale(_normalize_signed(state.divergence, max_div), scale)

    # 오른쪽 패널: MAC 면 속도를 셀 중심으로 평균한 뒤 속도 크기를 표시한다.
    uc, vc = cell_centered_velocity(state.u, state.v)
    speed = _upscale(_normalize_positive(np.sqrt(uc * uc + vc * vc)), scale)

    # 패널 사이에 어두운 세로 여백을 넣어 세 물리량을 구분한다.
    gutter = np.full((config.ny * scale, 8, 3), 18, dtype=np.uint8)
    return np.concatenate([dye, gutter, divergence, gutter, speed], axis=1)
```

왼쪽 패널은 염료다. 사용자가 주입한 RGB 농도가 속도장을 따라 어떻게 움직이는지 보여준다.

가운데 패널은 발산이다. 양수와 음수를 서로 다른 색으로 보여주며, 비압축성 조건이 얼마나 깨졌는지 확인하는 디버그 화면이다. 압력 투영이 잘 작동하면 발산은 전체적으로 작아야 한다.

오른쪽 패널은 속도 크기다. 셀 중심 속도 크기를 다음처럼 계산한다.

```python
def cell_centered_velocity(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # 셀 중심 u는 왼쪽/오른쪽 u 면 속도의 평균이다.
    uc = 0.5 * (u[:, 1:] + u[:, :-1])

    # 셀 중심 v는 아래/위 v 면 속도의 평균이다.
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

# 렌더링/기록용 속도 크기를 계산하기 위해 면 속도를 셀 중심 속도로 바꾼다.
uc, vc = cell_centered_velocity(state.u, state.v)
writer.writerow(
    {
        "frame": frame,
        # 압력 투영 전후 최대 발산. projection_after가 작아야 비압축성 보정이 잘 된 것이다.
        "projection_before": telemetry["projection_before"],
        "projection_after": telemetry["projection_after"],
        # 염료와 속도 값이 비정상적으로 커지는지 확인하는 안정성 지표다.
        "max_dye": float(np.max(state.dye)),
        "max_speed": float(np.max(np.sqrt(uc * uc + vc * vc))),
    }
)

# 현재 상태를 3패널 PNG 프레임으로 저장한다.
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
