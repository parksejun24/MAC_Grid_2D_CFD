# 2D MAC Grid Fluid Simulator 핵심 코드와 유체역학 원리

이 문서는 현재 구현된 2D 비압축성 MAC grid 유체 시뮬레이터의 핵심 코드를 함수별로 뽑아 설명한다. 목표는 코드 구조를 읽는 것뿐 아니라, 각 함수가 어떤 유체역학 방정식과 수치해석 절차를 구현하는지 연결해서 이해하는 것이다.

## 1. 전체 시간 스텝

코드 위치: `src/macfluid/simulation.py`

핵심 함수:

```python
def step(
    state: FluidState,
    config: SimConfig,
    dt: float,
    mouse_input: MouseInput | None = None,
) -> dict[str, float]:
    if mouse_input is not None and mouse_input.pressed:
        apply_mouse_force(...)
    apply_boundaries(state, config)
    advect_velocity(state, config, dt)
    apply_boundaries(state, config)
    state.divergence[:, :] = compute_divergence(state.u, state.v, config)
    before, after = project(state, config, dt)
    advect_dye(state, config, dt)
    if mouse_input is not None and mouse_input.pressed:
        inject_mouse_dye(...)
    state.dye *= float(np.exp(-config.dye_decay * dt))
```

이 함수가 한 프레임의 물리 업데이트 순서를 정의한다.

실행 순서는 다음과 같다.

1. 마우스 힘을 속도장에 더한다.
2. 벽 경계조건을 적용한다.
3. 속도장을 자기 자신으로 이류한다.
4. 압력 투영으로 비압축성 조건을 복구한다.
5. 투영된 속도장으로 염료를 이류한다.
6. 마우스 염료를 주입한다.
7. 염료를 감쇠시킨다.

유체역학적으로는 Navier-Stokes 방정식을 한 번에 직접 푸는 것이 아니라 operator splitting으로 나누어 푼다.

```text
외력 -> 이류 -> 압력 투영 -> 스칼라 이류
```

현재 버전은 점성항을 제외한 비압축성 유체다.

```text
du/dt + (u . grad)u = -1/rho grad p + f
div u = 0
```

여기서 `advect_velocity()`가 `(u . grad)u`, `apply_mouse_force()`가 `f`, `project()`가 `-grad p / rho`와 `div u = 0`을 담당한다.

## 2. 격자와 상태 배열

코드 위치: `src/macfluid/state.py`, `src/macfluid/grid.py`

핵심 배열:

```python
pressure = np.zeros((config.ny, config.nx), dtype=np.float64)
divergence = np.zeros_like(pressure)
dye = np.zeros((config.ny, config.nx, 3), dtype=np.float64)
u = np.zeros((config.ny, config.nx + 1), dtype=np.float64)
v = np.zeros((config.ny + 1, config.nx), dtype=np.float64)
```

현재 구현은 NumPy 배열을 `[j, i]` 순서로 저장한다. 즉 첫 번째 축은 y 방향 row, 두 번째 축은 x 방향 column이다.

MAC grid의 핵심은 압력, 발산, 염료는 셀 중심에 두고, 속도 성분은 셀 면에 둔다는 점이다.

```text
pressure[j, i], dye[j, i] : 셀 중심
u[j, i]                   : x 방향 면 속도
v[j, i]                   : y 방향 면 속도
```

좌표 함수:

```python
def cell_center_xy(config: SimConfig, i: int, j: int) -> tuple[float, float]:
    return (i + 0.5) * config.dx, (j + 0.5) * config.dy

def u_face_center_xy(config: SimConfig, i: int, j: int) -> tuple[float, float]:
    return i * config.dx, (j + 0.5) * config.dy

def v_face_center_xy(config: SimConfig, i: int, j: int) -> tuple[float, float]:
    return (i + 0.5) * config.dx, j * config.dy
```

이 위치 정의가 중요한 이유는 발산과 압력 구배가 셀의 양쪽 면 값을 자연스럽게 차분할 수 있게 만들기 때문이다. MAC grid는 collocated grid보다 압력-속도 decoupling 문제를 피하기 쉽고, 비압축성 조건을 더 안정적으로 적용할 수 있다.

## 3. 경계조건

코드 위치: `src/macfluid/boundaries.py`

핵심 함수:

```python
def apply_boundaries(...):
    u_arr[:, 0] = 0.0
    u_arr[:, -1] = 0.0
    v_arr[0, :] = 0.0
    v_arr[-1, :] = 0.0
```

닫힌 박스 경계에서 벽을 통과하는 법선 속도를 0으로 만든다.

```text
왼쪽/오른쪽 벽: u = 0
아래/위 벽:     v = 0
```

이는 최소 free-slip에 가까운 경계조건이다. 접선 방향 속도까지 0으로 만드는 no-slip은 아직 구현하지 않았다.

경계조건은 다음 위치에서 반복 적용된다.

```text
마우스 힘 이후
속도 이류 이후
압력 투영 이후
```

이렇게 하는 이유는 각 연산이 벽 속도를 다시 오염시킬 수 있기 때문이다. 특히 압력 구배 보정과 이류는 내부 값을 갱신하면서 경계와 가까운 속도를 바꿀 수 있다.

## 4. Bilinear sampling

코드 위치: `src/macfluid/sampling.py`

핵심 함수:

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

Semi-Lagrangian 이류는 격자점이 아닌 임의의 물리 좌표에서 이전 값을 샘플링한다. 따라서 bilinear interpolation이 필요하다.

각 물리량은 저장 위치가 다르므로 world coordinate를 grid coordinate로 바꾸는 식도 다르다.

```python
def sample_scalar(field, x, y, config):
    gx = x / config.dx - 0.5
    gy = y / config.dy - 0.5

def sample_u(u, x, y, config):
    gx = x / config.dx
    gy = y / config.dy - 0.5

def sample_v(v, x, y, config):
    gx = x / config.dx - 0.5
    gy = y / config.dy
```

의미:

```text
셀 중심 scalar: x=(i+0.5)dx, y=(j+0.5)dy
u face:         x=i dx,       y=(j+0.5)dy
v face:         x=(i+0.5)dx,  y=j dy
```

이 offset을 잘못 두면 시각적으로는 염료가 움직여도 압력 투영, 발산, 이류가 서로 다른 위치의 값을 섞게 되어 물리적으로 틀어진다.

## 5. 발산 계산

코드 위치: `src/macfluid/operators.py`

핵심 함수:

```python
def compute_divergence(u: np.ndarray, v: np.ndarray, config: SimConfig) -> np.ndarray:
    return (u[:, 1:] - u[:, :-1]) / config.dx + (v[1:, :] - v[:-1, :]) / config.dy
```

각 셀 중심에서 발산을 계산한다.

```text
div u = du/dx + dv/dy
```

MAC grid에서는 셀의 오른쪽/왼쪽 u 면 속도와 위/아래 v 면 속도를 바로 쓸 수 있다.

```text
div[j, i] =
    (u[j, i+1] - u[j, i]) / dx
  + (v[j+1, i] - v[j, i]) / dy
```

비압축성 유체의 핵심 조건은 다음이다.

```text
div u = 0
```

발산이 양수면 셀에서 유체가 빠져나가는 양이 들어오는 양보다 많다는 뜻이고, 음수면 들어오는 양이 더 많다는 뜻이다. 압력 투영의 목적은 이 발산을 최대한 0에 가깝게 만드는 것이다.

## 6. 압력 Poisson solver

코드 위치: `src/macfluid/pressure.py`

핵심 함수:

```python
def solve_pressure_jacobi(
    pressure: np.ndarray,
    divergence: np.ndarray,
    config: SimConfig,
    dt: float,
    iterations: int | None = None,
) -> None:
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

압력 투영은 임시 속도 `u*`에서 압력 구배를 빼서 최종 속도 `u^{n+1}`를 만든다.

```text
u_new = u_star - dt/rho * grad p
```

최종 속도는 비압축성이어야 하므로:

```text
div u_new = 0
```

대입하면:

```text
div(u_star - dt/rho * grad p) = 0
div u_star - dt/rho * laplacian(p) = 0
laplacian(p) = rho/dt * div u_star
```

따라서 압력은 Poisson 방정식을 만족한다.

```text
laplacian(p) = rho / dt * divergence
```

정사각 균일 격자에서 Jacobi 업데이트는 다음과 같다.

```text
p[i,j] = 1/4 * (
    p[i+1,j] + p[i-1,j] + p[i,j+1] + p[i,j-1]
    - h^2 * rhs[i,j]
)
```

`_apply_pressure_neumann()`은 압력의 법선 방향 미분이 0이 되도록 경계값을 복사한다.

```python
p[:, 0] = p[:, 1]
p[:, -1] = p[:, -2]
p[0, :] = p[1, :]
p[-1, :] = p[-2, :]
```

이는 닫힌 벽에서 압력이 경계 밖으로 별도 기울기를 만들지 않도록 하는 조건이다.

마지막의 평균 제거:

```python
pressure -= float(np.mean(pressure))
```

압력 Poisson 방정식에서는 압력의 절대값이 아니라 압력 구배만 속도 보정에 쓰인다. 따라서 압력에 상수를 더해도 같은 물리 결과가 나오므로 평균을 0으로 맞춰 수치적으로 안정적인 기준을 둔다.

## 7. 압력 구배 차감과 projection

코드 위치: `src/macfluid/pressure.py`

핵심 함수:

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

u는 셀의 왼쪽/오른쪽 압력 차이를 사용하고, v는 아래/위 압력 차이를 사용한다.

```text
u face 보정:
u[j, i] -= dt/rho * (p[j, i] - p[j, i-1]) / dx

v face 보정:
v[j, i] -= dt/rho * (p[j, i] - p[j-1, i]) / dy
```

이 연산이 하는 일은 “속도장 중 압축/팽창을 만드는 gradient 성분을 제거하는 것”이다. Helmholtz-Hodge decomposition 관점에서는 임의의 속도장을 divergence-free 성분과 gradient 성분으로 분해하고, gradient 성분을 압력으로 제거한다.

전체 projection:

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

이 함수가 현재 프로그램에서 가장 중요한 물리 검증 지점이다. `before`와 `after`는 압력 투영 전후의 최대 발산을 나타내며, 구현이 잘 작동하면 `after`가 `before`보다 작아진다.

## 8. 속도 이류

코드 위치: `src/macfluid/advection.py`

핵심 함수:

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

속도 이류는 다음 항을 푸는 단계다.

```text
du/dt + (u . grad)u = 0
```

Semi-Lagrangian 방식은 현재 격자 위치 `x`에서 유체 입자가 한 스텝 전 어디 있었는지 역추적한다.

```text
x_prev = x - dt * u(x)
u_new(x) = u_old(x_prev)
```

이 구현은 u face와 v face가 서로 다른 위치에 있으므로 각각의 face 중심에서 역추적한다.

중요한 구현 포인트:

1. `old_u`, `old_v`를 복사해서 읽기 전용 원본으로 사용한다.
2. u face는 `u_face_center_xy()`에서 출발한다.
3. v face는 `v_face_center_xy()`에서 출발한다.
4. 역추적 위치에서 `sample_u()` 또는 `sample_v()`로 해당 성분만 다시 샘플링한다.
5. 마지막에 경계조건을 다시 적용한다.

이 방식은 안정적이지만 수치 확산이 있다. 즉 흐름이 시간이 지나며 조금씩 부드러워지고 에너지가 줄어드는 경향이 있다. 이후 고품질 개선에서는 RK2 backtrace, MacCormack, BFECC 등을 붙일 수 있다.

## 9. 염료 이류

코드 위치: `src/macfluid/advection.py`

핵심 함수:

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

염료는 유체에 실려 움직이는 passive scalar다. 염료 자체가 속도장을 바꾸지는 않는다.

방정식은 다음과 같다.

```text
dC/dt + u . grad C = 0
```

구현은 속도 이류와 같은 Semi-Lagrangian 역추적을 사용한다. 다만 염료는 셀 중심에 있으므로 `cell_center_xy()`에서 출발하고, 샘플링은 `sample_scalar()`를 사용한다.

마지막 줄:

```python
state.dye[:, :] = np.maximum(state.dye_next, 0.0)
```

보간과 수치 오차로 음수 색 값이 생기지 않도록 막는다.

## 10. 마우스 힘

코드 위치: `src/macfluid/interaction.py`

핵심 함수:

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

마우스 이동 속도를 외력처럼 속도장에 더한다.

```text
du/dt = f
u_new = u_old + dt * f
```

힘은 마우스 위치 주변에 Gaussian weight로 분포된다.

```python
def _weight(distance_sq: float, radius: float) -> float:
    return float(np.exp(-distance_sq / (2.0 * radius * radius)))
```

즉 마우스 중심에서 가장 강하고, 멀어질수록 부드럽게 약해진다. cutoff는 `3 * radius`로 두어 멀리 떨어진 격자까지 불필요하게 계산하지 않는다.

`_clamped_mouse_velocity()`는 너무 큰 마우스 속도 입력으로 수치적으로 비정상적인 폭발이 생기는 것을 막는다.

## 11. 마우스 염료 주입

코드 위치: `src/macfluid/interaction.py`

핵심 함수:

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

염료 주입은 물리적으로는 scalar source term에 해당한다.

```text
dC/dt + u . grad C = S
```

여기서 `S`가 마우스 위치 주변의 Gaussian source다.

속도 힘과 달리 염료는 셀 중심 scalar이므로 cell index 범위만 계산해서 주변 셀만 순회한다. 마지막의 `np.clip()`은 색 값이 과도하게 커지는 것을 막는다.

## 12. 렌더링

코드 위치: `src/macfluid/render.py`

핵심 함수:

```python
def render_dye(dye: np.ndarray, exposure: float = 1.5) -> np.ndarray:
    image = 1.0 - np.exp(-exposure * np.maximum(dye, 0.0))
    image = np.clip(image, 0.0, 1.0)
    image = np.flipud(image)
    return (image * 255.0 + 0.5).astype(np.uint8)
```

염료는 시뮬레이션 내부에서는 선형 농도 값이다. 화면에는 tone mapping을 적용한다.

```text
display = 1 - exp(-exposure * dye)
```

농도가 낮을 때는 거의 선형처럼 보이고, 농도가 높아질수록 1에 가까워지며 부드럽게 포화된다. `np.flipud()`는 시뮬레이션 좌표계가 y-up이고 이미지 좌표계가 top-row-first인 차이를 보정한다.

## 13. 현재 테스트가 검증하는 핵심 원리

주요 테스트 위치:

```text
tests/test_operators_projection.py
tests/test_advection.py
tests/test_interaction.py
tests/test_sampling.py
tests/test_boundaries.py
```

테스트별 의미:

| 테스트 | 검증하는 원리 |
| --- | --- |
| `test_analytic_divergence_u_x_v_minus_y_near_zero` | `u=x`, `v=-y`일 때 `du/dx + dv/dy = 1 - 1 = 0` |
| `test_divergence_formula_explicit_faces` | MAC face difference로 발산을 정확히 계산하는지 |
| `test_pressure_jacobi_rhs_scaling_mean_and_neumann` | Poisson RHS scaling, Neumann boundary, pressure gauge 제거 |
| `test_pressure_gradient_subtraction_sign` | 압력 구배 차감의 부호가 Navier-Stokes 식과 맞는지 |
| `test_projection_reduces_deliberate_divergence_by_10x` | 투영 후 발산이 크게 줄어드는지 |
| `test_scalar_dye_constant_velocity_moves_within_one_cell` | 일정 속도장에서 염료 centroid가 예상 거리만큼 이동하는지 |
| `test_velocity_advection_dt_zero_preserves_interior` | `dt=0`에서 속도 이류가 내부 값을 바꾸지 않는지 |
| `test_velocity_advection_rotation_or_taylor_green_sanity` | 회전형 속도장에서 이류 후 값이 유한하고 과도하게 폭발하지 않는지 |
| `test_mouse_force_injection_localized_and_directional` | 마우스 힘이 국소적이고 방향성을 유지하는지 |
| `test_mouse_input_caps_are_respected` | 입력 clamp가 수치 폭발을 제한하는지 |

## 14. 현재 구현의 물리적 범위

현재 구현된 범위:

```text
2D
균일 정사각 MAC grid
비압축성
상수 밀도
닫힌 벽
Semi-Lagrangian velocity advection
Semi-Lagrangian dye advection
Jacobi pressure solver
마우스 외력
마우스 염료 source
```

현재 의도적으로 제외된 범위:

```text
점성
부력
온도
장애물
자유표면
FLIP/PIC 입자
multigrid
MacCormack/BFECC
vorticity confinement
```

따라서 이 코드는 “상호작용 가능한 2D 비압축성 smoke/dye simulator의 최소 고품질 기반”으로 보는 것이 정확하다. 시각적 소용돌이는 이류와 마우스 힘에서 생기지만, 실제 난류 모델이나 와도 보존 항은 아직 없다.

## 15. 함수별 의존성 흐름

```text
SimConfig
  -> make_state
  -> grid coordinate helpers
  -> sampling
  -> compute_divergence
  -> solve_pressure_jacobi
  -> subtract_pressure_gradient
  -> project
  -> advect_velocity
  -> advect_dye
  -> apply_mouse_force / inject_mouse_dye
  -> step
  -> render_dye
```

가장 중요한 정확도 축은 다음 세 가지다.

1. MAC grid 위치 offset이 정확해야 한다.
2. 발산과 압력 구배의 차분 위치가 서로 맞아야 한다.
3. projection 이후 경계조건과 발산 감소가 테스트로 검증되어야 한다.

이 세 가지가 유지되면 이후 RK2, CG solver, MacCormack, vorticity confinement 같은 고급 기능을 추가해도 기반 물리가 무너지지 않는다.
