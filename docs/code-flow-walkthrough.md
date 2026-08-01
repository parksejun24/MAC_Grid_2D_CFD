# 2D MAC Grid CFD 코드 전체 흐름 해설

이 문서는 현재 구현된 Python/NumPy 기반 2D 비압축성 MAC Grid 유체 시뮬레이터를 코드 실행 순서대로 따라가기 위한 안내서이다. 각 단계에는 실제로 읽어야 할 파일과 라인 번호, 해당 코드가 맡는 역할, 그리고 그 구현 뒤에 있는 유체역학적 원리를 함께 적었다.

라인 번호는 이 문서를 작성한 시점의 코드 기준이다.

## 0. 전체 흐름 한눈에 보기

한 프레임은 `src/macfluid/simulation.py`의 `step()` 함수가 조립한다.

코드 기준:

- `src/macfluid/simulation.py:14` - `step()` 시작
- `src/macfluid/simulation.py:21` - 마우스 힘 적용
- `src/macfluid/simulation.py:31` - 벽 경계조건 적용
- `src/macfluid/simulation.py:32` - 속도 이류
- `src/macfluid/simulation.py:34` - 투영 전 발산 계산
- `src/macfluid/simulation.py:36` - 압력 투영
- `src/macfluid/simulation.py:37` - 염료 이류
- `src/macfluid/simulation.py:38` - 마우스 염료 주입
- `src/macfluid/simulation.py:48` - 염료 감쇠
- `src/macfluid/simulation.py:49` - 디버그 텔레메트리 반환

실행 순서는 다음과 같다.

1. 설정값을 만든다.
2. MAC Grid 상태 배열을 만든다.
3. 필요하면 화면 좌표를 물리 좌표로 바꾼다.
4. 마우스가 눌려 있으면 속도장에 외력을 더한다.
5. 벽을 관통하는 속도를 0으로 만든다.
6. 속도장을 자기 자신을 따라 이류시킨다.
7. 다시 벽 경계조건을 적용한다.
8. 투영 전 발산을 측정한다.
9. 압력 Poisson 방정식을 풀어 속도장을 비압축성에 가깝게 투영한다.
10. 투영된 속도장으로 염료를 이류시킨다.
11. 마우스가 눌려 있으면 염료를 주입한다.
12. 염료를 조금 감쇠시킨다.
13. 렌더링 또는 검증 스크립트가 결과를 이미지/영상/로그로 저장한다.

핵심 유체역학 원리는 비압축성 조건이다.

```text
div u = 0
```

즉, 각 셀 안으로 들어오는 유량과 나가는 유량이 같아야 한다. 코드에서는 임시 속도장을 만든 뒤 압력장을 계산하고, 속도에서 압력 구배를 빼서 발산을 줄인다.

## 1. 시뮬레이션 설정값 생성

먼저 읽을 코드:

- `src/macfluid/config.py:7` - `SimConfig`
- `src/macfluid/config.py:9` - `nx`
- `src/macfluid/config.py:10` - `ny`
- `src/macfluid/config.py:11` - `width`
- `src/macfluid/config.py:12` - `height`
- `src/macfluid/config.py:13` - `rho`
- `src/macfluid/config.py:14` - `dt`
- `src/macfluid/config.py:15` - `pressure_iterations`
- `src/macfluid/config.py:34` - `dx`
- `src/macfluid/config.py:38` - `dy`
- `src/macfluid/config.py:42` - `h`

`SimConfig`는 격자 크기, 물리 영역 크기, 밀도, 시간 간격, 압력 반복 횟수, 마우스 힘/염료 파라미터를 한 곳에 모은다.

중요한 구현 선택은 `src/macfluid/config.py:31`의 정사각형 셀 검사다. 현재 v1은 `dx == dy`를 요구한다. 압력 Poisson 식을 Jacobi로 풀 때 `h^2` 하나만 쓰면 되므로 구현이 단순해지고, 발산/압력 구배의 단위 실수를 줄일 수 있다.

유체역학적으로 `rho`는 밀도, `dt`는 한 번의 시간 적분 간격이다. 압력 투영에서는 다음 관계가 쓰인다.

```text
laplacian(p) = rho / dt * div(u*)
```

여기서 `u*`는 외력과 이류가 적용된 임시 속도장이다. `dt`가 작을수록 같은 발산을 고치기 위해 더 큰 압력 변화가 필요하므로 `rho / dt`가 우변에 들어간다.

## 2. MAC Grid 상태 배열 생성

먼저 읽을 코드:

- `src/macfluid/state.py:10` - `FluidState`
- `src/macfluid/state.py:21` - `validate()`
- `src/macfluid/state.py:38` - `make_state()`
- `src/macfluid/state.py:39` - `pressure`
- `src/macfluid/state.py:40` - `divergence`
- `src/macfluid/state.py:41` - `dye`
- `src/macfluid/state.py:42` - `u`
- `src/macfluid/state.py:43` - `v`
- `src/macfluid/state.py:50` - `dye_next`
- `src/macfluid/state.py:51` - `u_next`
- `src/macfluid/state.py:52` - `v_next`

현재 구현은 배열을 `[j, i]` 순서로 저장한다. 즉 첫 번째 축은 y 방향 행, 두 번째 축은 x 방향 열이다.

배열 크기는 다음과 같다.

```text
pressure   : (ny, nx)       셀 중심 압력
divergence : (ny, nx)       셀 중심 발산
dye        : (ny, nx, 3)    셀 중심 RGB 염료
u          : (ny, nx + 1)   세로 면에 놓인 x 방향 속도
v          : (ny + 1, nx)   가로 면에 놓인 y 방향 속도
```

MAC Grid에서 압력과 염료는 셀 중심에 있고, 속도 성분은 셀의 면에 있다. 이 배치는 비압축성 유체에서 매우 중요하다. 한 셀의 왼쪽/오른쪽 면에는 `u`, 아래/위 면에는 `v`가 있으므로 셀의 순유량을 바로 계산할 수 있다.

```text
div u = (u_right - u_left) / dx + (v_top - v_bottom) / dy
```

`dye_next`, `u_next`, `v_next`는 이류 결과를 받을 임시 버퍼다. 이류 중에 원본 배열을 바로 덮어쓰면 아직 계산하지 않은 셀이 이미 바뀐 값을 샘플링하게 된다. 그래서 이전 상태를 기준으로 새 상태를 계산하는 버퍼가 필요하다.

검증 코드:

- `tests/test_grid.py:13` - 기본 배열 shape 검증
- `tests/test_grid.py:21` - `state.validate(config)` 호출

## 3. 격자 좌표와 화면 좌표 변환

먼저 읽을 코드:

- `src/macfluid/grid.py:6` - `cell_center_xy()`
- `src/macfluid/grid.py:10` - `u_face_center_xy()`
- `src/macfluid/grid.py:14` - `v_face_center_xy()`
- `src/macfluid/grid.py:18` - `screen_to_world()`

각 배열 원소가 물리 공간의 어디에 있는지를 정의한다.

셀 중심:

```text
x = (i + 0.5) dx
y = (j + 0.5) dy
```

u 면:

```text
x = i dx
y = (j + 0.5) dy
```

v 면:

```text
x = (i + 0.5) dx
y = j dy
```

이 차이가 중요한 이유는 `u`와 `v`가 같은 위치에 있지 않기 때문이다. 임의 위치의 전체 속도 `(u, v)`를 얻으려면, `u` 배열은 u 면 좌표계로, `v` 배열은 v 면 좌표계로 각각 보간해야 한다.

`screen_to_world()`는 화면 좌표를 물리 좌표로 바꾼다. 화면에서는 보통 y가 아래로 증가하지만, 시뮬레이션 물리 좌표에서는 y가 위로 증가한다. 그래서 `src/macfluid/grid.py:30`에서 `1.0 - sy / screen_height`로 y축을 뒤집는다.

검증 코드:

- `tests/test_grid.py:24` - 셀 중심/u 면/v 면 위치 공식 검증
- `tests/test_grid.py:32` - 화면 좌표 y 반전과 clamp 검증

## 4. 보간 함수: 격자에 없는 위치를 읽는 방법

먼저 읽을 코드:

- `src/macfluid/sampling.py:8` - `bilinear_sample_grid()`
- `src/macfluid/sampling.py:30` - `sample_scalar()`
- `src/macfluid/sampling.py:36` - `sample_u()`
- `src/macfluid/sampling.py:42` - `sample_v()`
- `src/macfluid/sampling.py:48` - `sample_velocity()`

이류는 “현재 위치의 입자가 이전 시간에는 어디에 있었는가?”를 역추적한다. 그 이전 위치는 보통 격자점과 정확히 일치하지 않는다. 그래서 주변 네 값을 섞어 임의 위치의 값을 읽는 bilinear interpolation이 필요하다.

`bilinear_sample_grid()`의 핵심은 다음이다.

- `src/macfluid/sampling.py:9` - 배열 크기 확인
- `src/macfluid/sampling.py:10` - x 방향 배열 좌표 clamp
- `src/macfluid/sampling.py:11` - y 방향 배열 좌표 clamp
- `src/macfluid/sampling.py:12` - 왼쪽 아래 격자 인덱스
- `src/macfluid/sampling.py:14` - 오른쪽 이웃 인덱스
- `src/macfluid/sampling.py:16` - x 보간 비율
- `src/macfluid/sampling.py:17` - y 보간 비율
- `src/macfluid/sampling.py:18` - 네 이웃 값 읽기 시작
- `src/macfluid/sampling.py:22` - 네 값을 면적 가중치로 혼합

`sample_scalar()`는 셀 중심 값, 즉 염료 같은 값을 읽는다. 셀 중심은 `(i + 0.5, j + 0.5)`에 있으므로 `src/macfluid/sampling.py:31`과 `src/macfluid/sampling.py:32`에서 `-0.5` 오프셋을 뺀다.

`sample_u()`는 u 면 값을 읽는다. u는 x 방향으로는 정수 격자선 위에 있고 y 방향으로만 `0.5` 오프셋이 있으므로 `src/macfluid/sampling.py:37`은 `x / dx`, `src/macfluid/sampling.py:38`은 `y / dy - 0.5`다.

`sample_v()`는 반대로 x 방향만 `0.5` 오프셋이 있고 y 방향은 정수 격자선 위에 있으므로 `src/macfluid/sampling.py:43`과 `src/macfluid/sampling.py:44`가 다르게 생겼다.

검증 코드:

- `tests/test_sampling.py:6` - 선형 scalar field 보간 정확도
- `tests/test_sampling.py:18` - RGB 채널 보간 유지
- `tests/test_sampling.py:33` - MAC u/v 오프셋 검증
- `tests/test_sampling.py:57` - 경계 밖 샘플링 안정성

## 5. 마우스 힘: 외력으로 속도장 만들기

먼저 읽을 코드:

- `src/macfluid/interaction.py:13` - `MouseInput`
- `src/macfluid/interaction.py:21` - `_clamped_mouse_velocity()`
- `src/macfluid/interaction.py:29` - `_weight()`
- `src/macfluid/interaction.py:33` - `apply_mouse_force()`
- `src/macfluid/simulation.py:21` - `step()`에서 마우스 힘 호출

`MouseInput`은 마우스가 눌렸는지, 물리 좌표상 위치가 어디인지, 마우스 이동 속도가 얼마인지, 주입할 색이 무엇인지를 담는다.

`apply_mouse_force()`는 마우스 주변의 u/v 면에 속도를 더한다.

- `src/macfluid/interaction.py:42` - 마우스 위치를 실수 배열로 변환
- `src/macfluid/interaction.py:43` - 지나치게 큰 마우스 속도 제한
- `src/macfluid/interaction.py:44` - 영향 반경을 `3 * radius`까지 제한
- `src/macfluid/interaction.py:45` - 모든 u 면 순회
- `src/macfluid/interaction.py:47` - u 면의 물리 좌표 계산
- `src/macfluid/interaction.py:50` - x 방향 속도에 힘 추가
- `src/macfluid/interaction.py:51` - 모든 v 면 순회
- `src/macfluid/interaction.py:53` - v 면의 물리 좌표 계산
- `src/macfluid/interaction.py:56` - y 방향 속도에 힘 추가
- `src/macfluid/interaction.py:57` - 벽 경계조건 재적용

가중치는 `src/macfluid/interaction.py:29`에서 Gaussian 형태로 계산된다.

```text
weight = exp(-distance^2 / (2 radius^2))
```

이렇게 하면 마우스 중심에서는 힘이 강하고, 멀어질수록 부드럽게 약해진다. 갑자기 잘린 사각형 힘을 넣으면 속도장에 날카로운 불연속이 생기고 발산과 압력 진동이 커질 수 있다. Gaussian 힘은 부드러운 외력 분포를 만들기 때문에 시각 품질이 좋다.

유체역학적으로 이 단계는 Navier-Stokes 방정식의 외력항을 명시적으로 더하는 단계다.

```text
u* = u + dt * f
```

여기서 `f`는 마우스가 유체를 끌고 가는 힘이다.

검증 코드:

- `tests/test_interaction.py:30` - 마우스 힘이 국소적이고 방향성을 갖는지 검증
- `tests/test_interaction.py:52` - 마우스 속도 cap 검증

## 6. 벽 경계조건: 닫힌 용기 만들기

먼저 읽을 코드:

- `src/macfluid/boundaries.py:9` - `apply_boundaries()`
- `src/macfluid/boundaries.py:22` - 왼쪽 벽 u = 0
- `src/macfluid/boundaries.py:23` - 오른쪽 벽 u = 0
- `src/macfluid/boundaries.py:24` - 아래쪽 벽 v = 0
- `src/macfluid/boundaries.py:25` - 위쪽 벽 v = 0
- `src/macfluid/simulation.py:31` - 외력 후 경계조건
- `src/macfluid/simulation.py:33` - 속도 이류 후 경계조건
- `src/macfluid/pressure.py:58` - 압력 투영 시작 시 경계조건
- `src/macfluid/pressure.py:63` - 압력 투영 후 경계조건

닫힌 용기에서는 유체가 벽을 통과하면 안 된다. MAC Grid에서는 벽에 수직인 속도 성분만 0으로 만들면 최소한의 closed-wall 조건을 만족한다.

왼쪽/오른쪽 벽은 x 방향 법선이므로 `u`가 0이어야 한다. 아래/위 벽은 y 방향 법선이므로 `v`가 0이어야 한다.

현재 구현은 free-slip에 가까운 최소 경계조건이다. 벽을 따라 미끄러지는 접선 속도까지 0으로 만드는 no-slip은 아직 넣지 않았다. 초기 구현에서는 압력 투영과 이류의 정확도를 먼저 검증하는 것이 더 중요하기 때문에, 법선 속도만 강제하는 방식이 적절하다.

검증 코드:

- `tests/test_boundaries.py:6` - 벽 법선 속도 0 검증
- `tests/test_boundaries.py:18` - 외력/이류/투영 뒤에도 경계조건 유지 검증

## 7. 속도 이류: 유체가 자기 속도장을 따라 이동하는 단계

먼저 읽을 코드:

- `src/macfluid/advection.py:12` - `_clamp_world()`
- `src/macfluid/advection.py:32` - `advect_velocity()`
- `src/macfluid/advection.py:33` - 이전 u 복사
- `src/macfluid/advection.py:34` - 이전 v 복사
- `src/macfluid/advection.py:35` - u 면 순회
- `src/macfluid/advection.py:37` - u 면 물리 좌표
- `src/macfluid/advection.py:38` - 해당 위치의 전체 속도 샘플링
- `src/macfluid/advection.py:39` - 이전 위치 역추적
- `src/macfluid/advection.py:40` - 이전 위치에서 u 샘플링
- `src/macfluid/advection.py:41` - v 면 순회
- `src/macfluid/advection.py:43` - v 면 물리 좌표
- `src/macfluid/advection.py:44` - 해당 위치의 전체 속도 샘플링
- `src/macfluid/advection.py:45` - 이전 위치 역추적
- `src/macfluid/advection.py:46` - 이전 위치에서 v 샘플링
- `src/macfluid/advection.py:47` - u 결과 반영
- `src/macfluid/advection.py:48` - v 결과 반영
- `src/macfluid/advection.py:49` - 경계조건 재적용
- `src/macfluid/simulation.py:32` - `step()`에서 호출

속도 이류는 다음 방정식에 해당한다.

```text
du/dt + (u dot grad)u = 0
```

쉽게 말하면 “속도장 자체도 유체에 실려 이동한다”는 뜻이다. 물감이 흘러가는 것처럼 속도 패턴도 흐름을 따라 이동한다.

현재 구현은 Semi-Lagrangian Euler backtrace를 사용한다.

```text
x_prev = x - dt * velocity(x)
u_new(x) = u_old(x_prev)
```

이 방식은 격자점에서 앞으로 밀어내는 것이 아니라, 새 격자점에서 과거 위치를 거꾸로 찾아 샘플링한다. 그래서 큰 시간 간격에서도 폭발적으로 불안정해지기 어렵다. 대신 수치 확산이 있어 소용돌이가 점점 흐려지는 단점이 있다.

`old_u`, `old_v`를 복사하는 이유는 모든 새 값을 같은 시간의 옛 속도장에서 읽기 위해서다. 한 면을 계산하면서 바로 원본을 덮어쓰면 다음 면이 섞인 시간 상태를 읽게 되어 물리적으로 일관성이 깨진다.

검증 코드:

- `tests/test_advection.py:42` - `dt=0`에서 내부 속도 보존
- `tests/test_advection.py:59` - 회전/Taylor-Green류 속도장 sanity 검증
- `tests/test_advection.py:82` - 속도 이류 뒤 경계조건 재적용 검증

## 8. 발산 계산: 압축성과 비압축성의 측정값

먼저 읽을 코드:

- `src/macfluid/operators.py:8` - `compute_divergence()`
- `src/macfluid/simulation.py:34` - 투영 전 발산 저장
- `src/macfluid/simulation.py:35` - 최대 절댓값 발산 기록

발산은 한 셀에서 유체가 얼마나 생겨나거나 사라지는지를 나타낸다.

```text
div u = (u[j, i+1] - u[j, i]) / dx
      + (v[j+1, i] - v[j, i]) / dy
```

코드에서는 이 식이 `src/macfluid/operators.py:9` 한 줄에 벡터화되어 있다.

비압축성 유체에서는 밀도가 일정하고 부피가 보존되므로 발산이 0이어야 한다. 마우스 힘과 이류를 거치면 속도장이 발산을 갖게 될 수 있으므로, 바로 다음 단계에서 압력 투영으로 이를 줄인다.

검증 코드:

- `tests/test_operators_projection.py:7` - `u=x`, `v=-y`인 해석적 무발산장 검증
- `tests/test_operators_projection.py:20` - 네 면 속도로 발산을 계산하는 공식 검증

## 9. 압력 Poisson 방정식: 발산을 제거할 압력 찾기

먼저 읽을 코드:

- `src/macfluid/pressure.py:11` - `_apply_pressure_neumann()`
- `src/macfluid/pressure.py:18` - `solve_pressure_jacobi()`
- `src/macfluid/pressure.py:25` - 반복 횟수 결정
- `src/macfluid/pressure.py:26` - 이전 압력 버퍼
- `src/macfluid/pressure.py:27` - 새 압력 버퍼
- `src/macfluid/pressure.py:28` - 우변 `rho / dt * divergence`
- `src/macfluid/pressure.py:29` - `h^2`
- `src/macfluid/pressure.py:31` - Jacobi 반복 시작
- `src/macfluid/pressure.py:32` - 내부 압력 업데이트
- `src/macfluid/pressure.py:39` - 압력 Neumann 경계조건
- `src/macfluid/pressure.py:40` - 버퍼 swap
- `src/macfluid/pressure.py:42` - 결과 압력 복사
- `src/macfluid/pressure.py:43` - 압력 평균 제거

압력 투영의 목표는 임시 속도 `u*`에서 어떤 scalar 압력장 `p`의 구배를 빼면 발산이 줄어드는 압력장을 찾는 것이다.

```text
u_next = u* - dt / rho * grad(p)
```

여기에 `div(u_next) = 0`을 요구하면 다음 Poisson 방정식이 나온다.

```text
laplacian(p) = rho / dt * div(u*)
```

정사각형 균일 격자에서는 내부 셀 압력 업데이트가 다음 형태가 된다.

```text
p_new = (p_right + p_left + p_top + p_bottom - h^2 * rhs) / 4
```

이 식이 `src/macfluid/pressure.py:32`부터 `src/macfluid/pressure.py:38`까지 구현되어 있다.

`_apply_pressure_neumann()`은 벽에서 압력의 법선 방향 기울기를 0에 가깝게 만드는 조건이다. 닫힌 벽에서는 벽 밖으로 유체가 흐르지 않으므로, 압력도 벽 바깥 방향으로 특별한 변화가 있다고 두지 않는 방식이다.

`src/macfluid/pressure.py:43`에서 평균 압력을 빼는 이유는 압력은 절댓값이 아니라 기울기만 속도 보정에 영향을 주기 때문이다. 모든 셀 압력에 같은 상수를 더해도 `grad(p)`는 바뀌지 않는다. 따라서 평균을 0으로 맞추면 디버깅과 테스트가 쉬워진다.

검증 코드:

- `tests/test_operators_projection.py:33` - RHS scaling, 평균 제거, Neumann 경계 검증

## 10. 압력 구배 차감: 속도장을 비압축성 공간으로 투영

먼저 읽을 코드:

- `src/macfluid/pressure.py:46` - `subtract_pressure_gradient()`
- `src/macfluid/pressure.py:53` - u 면 속도 보정
- `src/macfluid/pressure.py:54` - v 면 속도 보정
- `src/macfluid/pressure.py:57` - `project()`
- `src/macfluid/pressure.py:58` - 투영 전 경계조건
- `src/macfluid/pressure.py:59` - 투영 전 발산 계산
- `src/macfluid/pressure.py:60` - 투영 전 최대 발산
- `src/macfluid/pressure.py:61` - 압력 해 계산
- `src/macfluid/pressure.py:62` - 압력 구배 차감
- `src/macfluid/pressure.py:63` - 투영 후 경계조건
- `src/macfluid/pressure.py:64` - 투영 후 발산 계산
- `src/macfluid/pressure.py:65` - 투영 후 최대 발산

압력 구배 차감은 MAC Grid와 잘 맞는다. u는 셀 좌우 면에 있으므로 양쪽 셀 중심 압력 차이로 x 방향 압력 구배를 계산한다.

```text
u[j, i] -= dt / rho * (p[j, i] - p[j, i-1]) / dx
```

코드에서는 내부 u 면 전체에 대해 `src/macfluid/pressure.py:53`에서 벡터화하여 계산한다.

v는 셀 아래/위 면에 있으므로 아래/위 셀 중심 압력 차이로 y 방향 압력 구배를 계산한다.

```text
v[j, i] -= dt / rho * (p[j, i] - p[j-1, i]) / dy
```

코드에서는 `src/macfluid/pressure.py:54`에 해당한다.

이 단계가 “projection”인 이유는 임의의 속도장을 비압축성 조건을 만족하는 속도장에 가깝게 사영하기 때문이다. 완벽히 0이 되지 않는 이유는 Jacobi 반복 횟수가 유한하고, 경계와 이산화 오차가 있기 때문이다. 그래서 테스트에서는 0을 요구하지 않고 “충분히 크게 감소”를 요구한다.

검증 코드:

- `tests/test_operators_projection.py:49` - 압력 구배 부호 검증
- `tests/test_operators_projection.py:60` - 투영 후 발산 10배 이상 감소 검증
- `tests/test_operators_projection.py:75` - 유한성, shape, 경계조건 유지 검증

## 11. 염료 이류: 보이는 물감을 속도장에 실어 보내기

먼저 읽을 코드:

- `src/macfluid/advection.py:19` - `advect_dye()`
- `src/macfluid/advection.py:20` - 이전 염료 복사
- `src/macfluid/advection.py:21` - 이전 u 복사
- `src/macfluid/advection.py:22` - 이전 v 복사
- `src/macfluid/advection.py:23` - 셀 순회
- `src/macfluid/advection.py:25` - 셀 중심 좌표
- `src/macfluid/advection.py:26` - 셀 중심 속도 샘플링
- `src/macfluid/advection.py:27` - 이전 위치 역추적
- `src/macfluid/advection.py:28` - 이전 위치의 염료 샘플링
- `src/macfluid/advection.py:29` - 음수 염료 방지
- `src/macfluid/simulation.py:37` - `step()`에서 호출

염료는 유체의 밀도나 압력에 영향을 주지 않는 passive scalar로 구현되어 있다. 즉, 염료는 흐름을 보여주는 시각적 추적자이며 유체를 밀거나 당기지 않는다.

염료 이류 식은 다음과 같다.

```text
dye_next(x) = dye_old(x - dt * velocity(x))
```

속도 이류와 같은 Semi-Lagrangian 역추적 구조를 사용한다. 다만 염료는 셀 중심에 있으므로 `cell_center_xy()`와 `sample_scalar()`를 사용한다.

`np.maximum(state.dye_next, 0.0)`은 보간과 수치 오차로 음수 색상이 생기지 않도록 막는다. 염료 농도는 물리적으로 음수가 될 수 없고, 렌더링에서도 음수 색은 의미가 없다.

검증 코드:

- `tests/test_advection.py:16` - 일정 속도장에서 염료 중심이 한 셀 이내로 이동하는지 검증
- `tests/test_advection.py:32` - 염료 이류 후 값이 유한하고 shape가 유지되는지 검증

## 12. 마우스 염료 주입: 화면에 보이는 유체 만들기

먼저 읽을 코드:

- `src/macfluid/interaction.py:60` - `inject_mouse_dye()`
- `src/macfluid/interaction.py:69` - 마우스 위치 변환
- `src/macfluid/interaction.py:70` - RGB 색상 변환
- `src/macfluid/interaction.py:71` - RGB shape 검증
- `src/macfluid/interaction.py:73` - 영향 반경 설정
- `src/macfluid/interaction.py:74` - x 방향 최소 셀
- `src/macfluid/interaction.py:75` - x 방향 최대 셀
- `src/macfluid/interaction.py:76` - y 방향 최소 셀
- `src/macfluid/interaction.py:77` - y 방향 최대 셀
- `src/macfluid/interaction.py:78` - 주변 셀만 순회
- `src/macfluid/interaction.py:80` - 셀 중심 좌표
- `src/macfluid/interaction.py:83` - RGB 염료 주입
- `src/macfluid/interaction.py:84` - 염료 상한 clamp
- `src/macfluid/simulation.py:38` - 마우스가 눌린 경우 호출

마우스 염료 주입은 속도장에 영향을 주지 않는다. 사용자가 흐름을 볼 수 있도록 RGB 농도를 셀 중심에 더한다.

속도 힘과 마찬가지로 Gaussian 가중치를 사용한다. 중심 근처에는 염료가 진하게 들어가고 가장자리로 갈수록 부드럽게 옅어진다. 이 방식은 점 하나만 찍는 것보다 보간과 이류 결과가 자연스럽고, 영상에서 흐름 구조가 잘 드러난다.

`src/macfluid/interaction.py:74`부터 `src/macfluid/interaction.py:77`까지는 모든 셀을 순회하지 않고 마우스 주변 범위만 순회하기 위한 최적화다. 현재 속도 힘은 모든 면을 순회하지만, 염료 주입은 이미 국소 인덱스 순회로 구현되어 있다.

검증 코드:

- `tests/test_interaction.py:14` - 염료 주입이 국소적으로 발생하는지 검증
- `tests/test_interaction.py:64` - 화면 좌표 변환 후 같은 world input으로 연결되는지 검증

## 13. 염료 감쇠: 화면이 포화되지 않게 만들기

먼저 읽을 코드:

- `src/macfluid/config.py:16` - `dye_decay`
- `src/macfluid/simulation.py:48` - 지수 감쇠 적용

매 프레임 염료를 계속 주입하면 색상이 무한히 쌓여 전체 화면이 포화된다. 그래서 다음 식으로 염료를 조금씩 줄인다.

```text
dye *= exp(-dye_decay * dt)
```

이것은 물리적으로는 확산, 흡수, 희석을 단순화한 시각 효과에 가깝다. 실제 점성/확산 방정식을 푸는 것은 아니지만, 시각 품질과 디버깅을 위해 유용하다.

## 14. 렌더링: 염료 배열을 PNG 이미지로 변환

먼저 읽을 코드:

- `src/macfluid/render.py:17` - `render_dye()`
- `src/macfluid/render.py:18` - exponential tone mapping
- `src/macfluid/render.py:19` - 0~1 clamp
- `src/macfluid/render.py:21` - y축 뒤집기
- `src/macfluid/render.py:22` - uint8 RGB 변환
- `src/macfluid/render.py:30` - `write_png()`
- `src/macfluid/render.py:42` - CLI `main()`
- `src/macfluid/render.py:50` - 렌더링용 config 생성
- `src/macfluid/render.py:51` - 상태 생성
- `src/macfluid/render.py:53` - 고정 마우스 입력 생성
- `src/macfluid/render.py:59` - 여러 step 실행
- `src/macfluid/render.py:61` - PNG 저장

`render_dye()`는 염료 농도를 바로 `0~255`로 선형 변환하지 않고 다음 tone mapping을 적용한다.

```text
image = 1 - exp(-exposure * dye)
```

이 방식은 작은 농도 차이를 잘 보이게 하면서, 큰 농도는 부드럽게 1에 가까워지게 한다. 그래서 염료가 조금 쌓여도 화면에 잘 드러나고, 너무 진한 부분은 과하게 튀지 않는다.

`src/macfluid/render.py:21`에서 `np.flipud()`를 쓰는 이유는 시뮬레이션 배열은 물리 좌표 y-up 기준이지만, 이미지 파일은 첫 행이 화면 위쪽이기 때문이다.

`write_png()`는 외부 이미지 라이브러리 없이 PNG를 직접 쓴다. 테스트와 원격 검증 환경에서 display server나 GUI가 없어도 결과 이미지를 만들 수 있게 하려는 선택이다.

검증 코드:

- `tests/test_render.py:6` - 렌더링 결과 dtype/shape/range 검증
- `tests/test_simulation_smoke.py:55` - headless PNG 출력 검증

## 15. 전체 step 반환값: 투영 품질을 숫자로 확인하기

먼저 읽을 코드:

- `src/macfluid/simulation.py:20` - `pre_projection_divergence` 초기화
- `src/macfluid/simulation.py:34` - 투영 직전 발산 계산
- `src/macfluid/simulation.py:35` - 투영 직전 최대 발산 저장
- `src/macfluid/simulation.py:36` - `project()`가 before/after 반환
- `src/macfluid/simulation.py:49` - telemetry dict 반환

시뮬레이션은 보기 좋은 염료 영상만으로는 물리적으로 맞는지 알기 어렵다. 그래서 `step()`은 다음 값을 반환한다.

```text
pre_projection_divergence
projection_before
projection_after
```

`projection_after`가 `projection_before`보다 충분히 작아야 압력 투영이 역할을 하고 있다는 뜻이다. 이 값은 영상 검증 스크립트와 테스트에서 사용된다.

검증 코드:

- `tests/test_simulation_smoke.py:39` - 속도 이류 뒤 압력 투영이 발산을 줄이는지 검증

## 16. 검증 영상 생성 흐름

먼저 읽을 코드:

- `scripts/record_validation.py:23` - signed field 정규화
- `scripts/record_validation.py:32` - positive field 정규화
- `scripts/record_validation.py:46` - 3패널 프레임 조립
- `scripts/record_validation.py:56` - 시간에 따라 움직이는 마우스 입력
- `scripts/record_validation.py:78` - CLI `main()`
- `scripts/record_validation.py:91` - 검증용 config 생성
- `scripts/record_validation.py:97` - 상태 생성
- `scripts/record_validation.py:101` - telemetry CSV 열기
- `scripts/record_validation.py:113` - 프레임 루프
- `scripts/record_validation.py:115` - `step()` 실행
- `scripts/record_validation.py:116` - 셀 중심 속도 계산
- `scripts/record_validation.py:117` - telemetry 기록
- `scripts/record_validation.py:126` - 검증 프레임 PNG 저장

검증 영상의 한 프레임은 `scripts/record_validation.py:46`의 `_compose_frame()`에서 세 패널로 합쳐진다.

왼쪽:

- `render_dye(state.dye, exposure=2.0)`
- RGB 염료가 실제로 어떻게 움직이는지 보여준다.

가운데:

- `_normalize_signed(state.divergence, max_div)`
- 발산을 색으로 보여준다.
- 양수와 음수가 서로 다른 색으로 나타나므로 압축/팽창 영역을 볼 수 있다.

오른쪽:

- `sqrt(uc * uc + vc * vc)`
- 셀 중심 속도 크기를 보여준다.
- 마우스 힘과 투영 뒤 속도 에너지가 어디에 분포하는지 확인할 수 있다.

`scripts/record_validation.py:117`부터 `scripts/record_validation.py:124`까지는 각 프레임의 `projection_before`, `projection_after`, `max_dye`, `max_speed`를 CSV로 남긴다. 영상만 보지 않고 숫자로도 안정성을 확인하려는 목적이다.

## 17. 테스트가 보장하는 성공 기준

현재 테스트 묶음은 코드 흐름별로 다음을 확인한다.

1. Grid와 좌표
   - `tests/test_grid.py:13` - 배열 shape
   - `tests/test_grid.py:24` - MAC 위치 공식
   - `tests/test_grid.py:32` - 화면 좌표 변환

2. Sampling
   - `tests/test_sampling.py:6` - 선형장 bilinear 정확도
   - `tests/test_sampling.py:18` - RGB 보간
   - `tests/test_sampling.py:33` - u/v staggered offset
   - `tests/test_sampling.py:57` - 경계 샘플링

3. Divergence와 Projection
   - `tests/test_operators_projection.py:7` - 해석적 무발산장
   - `tests/test_operators_projection.py:20` - 발산 공식
   - `tests/test_operators_projection.py:33` - 압력 Poisson solver
   - `tests/test_operators_projection.py:49` - 압력 구배 부호
   - `tests/test_operators_projection.py:60` - 투영 후 발산 감소
   - `tests/test_operators_projection.py:75` - 유한성/경계 유지

4. Advection
   - `tests/test_advection.py:16` - 염료 이동
   - `tests/test_advection.py:32` - 염료 shape/finite
   - `tests/test_advection.py:42` - `dt=0` 속도 보존
   - `tests/test_advection.py:59` - 회전류 sanity
   - `tests/test_advection.py:82` - 이류 후 경계조건

5. Mouse interaction
   - `tests/test_interaction.py:14` - 국소 염료 주입
   - `tests/test_interaction.py:30` - 국소/방향성 마우스 힘
   - `tests/test_interaction.py:52` - 마우스 속도 제한
   - `tests/test_interaction.py:64` - screen-to-world 연결

6. Full step과 headless output
   - `tests/test_simulation_smoke.py:17` - 짧은 timestep loop 안정성
   - `tests/test_simulation_smoke.py:39` - projection이 advection 뒤에 수행되고 발산을 감소시키는지
   - `tests/test_simulation_smoke.py:55` - display 없이 PNG 생성

## 18. 코드 흐름을 직접 따라가는 추천 순서

처음 코드를 읽는다면 다음 순서가 가장 좋다.

1. `src/macfluid/config.py:7`에서 설정값을 본다.
2. `src/macfluid/state.py:38`에서 어떤 배열이 만들어지는지 본다.
3. `src/macfluid/grid.py:6`에서 각 배열 원소가 물리적으로 어디에 놓이는지 본다.
4. `src/macfluid/sampling.py:8`에서 격자 사이 값을 어떻게 읽는지 본다.
5. `src/macfluid/simulation.py:14`에서 한 프레임의 순서를 본다.
6. `src/macfluid/interaction.py:33`에서 마우스 힘이 속도장에 들어가는 방식을 본다.
7. `src/macfluid/advection.py:32`에서 속도 이류를 본다.
8. `src/macfluid/operators.py:8`에서 발산 계산식을 본다.
9. `src/macfluid/pressure.py:57`에서 압력 투영 전체 흐름을 본다.
10. `src/macfluid/advection.py:19`에서 염료 이류를 본다.
11. `src/macfluid/interaction.py:60`에서 염료 주입을 본다.
12. `src/macfluid/render.py:17`에서 염료가 이미지로 바뀌는 방식을 본다.
13. `scripts/record_validation.py:46`에서 검증 영상의 세 패널이 어떻게 만들어지는지 본다.

## 19. 왜 이 구조가 디버깅에 유리한가

이 구현은 “보이는 결과”보다 “검증 가능한 물리 연산”을 먼저 분리한다.

`compute_divergence()`는 속도장이 비압축성인지 숫자로 판단한다. `solve_pressure_jacobi()`는 그 발산을 줄이기 위한 압력을 계산한다. `subtract_pressure_gradient()`는 압력장을 속도장에 반영한다. 이 세 부분이 신뢰되어야 마우스 힘, 염료, 렌더링이 붙어도 원인을 추적할 수 있다.

염료는 마지막에 붙는 passive scalar이기 때문에, 염료가 예쁘게 보여도 solver가 맞는지는 별도로 확인해야 한다. 그래서 `step()`이 발산 telemetry를 반환하고, 검증 영상도 염료/발산/속도 크기를 나란히 보여준다.

## 20. 현재 구현의 범위와 다음 개선 방향

현재 구현에 포함된 기능:

- 2D 균일 직교 격자
- MAC Grid 속도 배치
- 닫힌 벽의 법선 속도 경계조건
- Semi-Lagrangian 속도/염료 이류
- Jacobi 압력 Poisson solver
- 압력 투영
- RGB 염료
- 마우스 힘과 염료 주입
- Headless PNG 렌더링
- 검증 영상과 telemetry 생성

아직 포함하지 않은 기능:

- 점성
- vorticity confinement
- 장애물
- 자유표면
- FLIP/PIC 입자
- buoyancy
- multigrid 또는 CG 압력 solver
- 실시간 GUI

다음 개선은 압력 투영 테스트를 유지한 채 하나씩 붙이는 것이 좋다. 특히 Jacobi를 Gauss-Seidel/CG/multigrid로 바꾸거나, Euler backtrace를 RK2/MacCormack으로 바꿀 때는 `projection_after < projection_before`와 보간 테스트를 계속 통과해야 한다.

