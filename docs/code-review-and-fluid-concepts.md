# MAC Grid 2D CFD 통합 코드 리뷰와 유체역학 개념

이 문서는 세 기존 문서의 전체 설명을 한곳에 보존하면서 현재 코드를 읽는 출발점을 제공한다. 아래 보존본의 내장 코드는 해당 작성 시점의 설명이다. 실행 동작이나 옵션이 바뀐 항목은 「현재 구현」을 우선한다.

## 현재 구현

### 염료 모드의 물리 및 코드 흐름

`src/macfluid/simulation.py`의 `step()`은 마우스 외력, 닫힌 외벽 적용, 속도 이류, 압력 투영, 염료 이류와 주입, 지수 감쇠를 차례로 실행한다. `state.py`의 MAC 격자는 셀 중심 압력과 염료, 수직 면의 `u`, 수평 면의 `v`를 사용한다. `boundaries.py`는 벽의 법선 속도를 0으로 둔다. `pressure.py`는 Jacobi 반복과 압력 구배 차감으로 발산을 줄인다.

현재 `advection.py`는 RK2 중점 역추적을 사용한다. 출발점의 구 값을 보간해 예측하고, 같은 속도장으로 역방향 이류한 값을 구해 MacCormack의 절반 왕복 오차를 보정한다. 보정값을 출발점 인접 표본의 범위로 제한한다. 역추적이 닫힌 경계를 벗어나면 예측값을 쓴다. RGB 염료의 제한은 채널별로 적용된다. 압력 투영은 이류 뒤에 실행된다.

### 세 가지 실행 모드와 계산 경로

`python3 -m macfluid`는 Tk GUI를 연다. GUI의 **염료로 보기**는 실시간 닫힌 상자 계산을 별도 창에서 실행한다. **에어포일 풍동**은 NACA 형상을 생성하고 오프라인으로 영상 프레임을 계산한다. **사용자 형상 풍동**은 `x,y` 헤더를 가진 닫힌 2D 외곽선 CSV를 읽고 MAC 격자에서 계산한다. 풍동 결과는 기본으로 `~/Downloads` 아래의 새 폴더에 저장한다. 결과에 영상 또는 PNG 프레임, `final.png`, `settings.json`, `telemetry.csv`가 들어간다.

에어포일 CLI의 기본 해법은 `src/macfluid/vortex_panel.py`의 `VortexPanelSolver`다. `--solver mac`을 지정하면 이전 격자 풍동 경로를 실행한다. 사용자 형상 풍동은 `src/macfluid/tunnel_solver.py`의 MAC 경로를 사용한다. 이 경로의 입구는 지정한 속도, 출구는 기준 압력을 적용하고, 고체 표면에서 상대 법선 속도를 0으로 맞춘다. 장애물은 격자 셀로 근사하며 압력 방정식은 전처리 켤레기울기법으로 푼다.

### 비정상 와류 패널법의 계산 순서

NACA 4·5·기본 63–67 계열의 닫힌 외곽선을 만든 뒤 표면을 패널로 나눈다. `VortexPanelSolver._panel_basis()`는 각 패널에서 강도가 선형으로 변하는 와류층의 속도 영향을 적분한다. 각 패널 중심에서 자유류, 결합 와류, 기존 후류 와류, 새로 방출할 후류 와류가 만드는 법선 속도의 합을 표면 이동 속도의 법선 성분과 맞춘다. 뒷전 양쪽 와류층 강도의 합이 0인 쿠타 조건과 전체 순환 예산을 같은 선형계에 포함한다.

$$
(\mathbf U_\infty+\mathbf u_\mathrm{bound}+\mathbf u_\mathrm{wake}-\mathbf U_\mathrm{wall})\cdot\mathbf n=0,
\qquad \Gamma_\mathrm{bound}+\Gamma_\mathrm{wake}=0.
$$

켈빈 순환정리에 따라 새 후류의 순환량은 그 순간의 결합 순환 변화에 맞춰 결정된다. 후류는 유한 코어 반경의 이산 와류로 나타낸다. 기존 후류를 유도 속도에 따라 RK2 중점 방식으로 이동한 뒤, 새 표면 강도와 새 후류 와류를 푼다. 이동 단계의 표면 강도와 자세는 직전 해에서 가져오고, 중점에서는 기존 후류 입자와 유도 속도 평가 위치를 모두 함께 이동시킨다. 후류를 전부 보존하므로 실행이 길어질수록 와류 간 상호작용 비용이 커진다.

강체 회전에서는 법선과 패널이 함께 회전하므로 표면 패널끼리의 영향 계수가 일정하다. 초기화에서 표면 영향행렬과 쿠타 행을 합친 행렬의 역을 계산해 재사용한다. 매 스텝에서는 벽·자유류·기존 후류가 만든 우변과 새 후류의 단위 강도 응답에 이 행렬을 적용하고 켈빈 식을 스칼라 방정식으로 풀어 두 표면 응답을 합친다. 이 방식은 표면과 새 후류를 함께 푸는 연립식의 블록 소거다.

영상 프레임은 요청한 시각의 속력 또는 와도를 `--sample-width`로 지정한 가로 표본 수에서 평가하고 최종 픽셀로 선형 보간한다. 익형 외곽선의 내부는 출력 픽셀 위치에서 따로 계산한다. `--video-width`와 `--video-height`는 결과 파일 해상도이며 패널 수와 독립이다. `--height`는 패널 영상의 물리적 세로 표시 범위를 정하고 생략하면 영상 종횡비를 따른다. 패널 경로의 표시 영역은 자유류의 관찰 창이다. 시간 스텝 상한은 사용자 지정 `--dt`, 자유류가 ¼ 코드 길이를 가는 시간, 그리고 받음각 스윕의 최대 각속도에 따른 2° 회전 시간 중 가장 엄격한 값이다. 프레임 시각에 맞춰 마지막 스텝을 추가로 줄인다.

`--panels`는 짝수이며 최소 8이다. 패널 경로에는 `--field speed`와 `--field vorticity`가 있다. 압력장과 `--nx`, `--ny`, `--cfl`, `--pressure-iterations`는 `--solver mac`에서 사용한다. 패널 결과의 `wake.csv`에는 최종 후류 와류의 위치와 순환이 저장된다. `telemetry.csv`에는 결합·후류·전체 순환, 새 후류 순환, 경계 법선 잔차, 쿠타 조건 잔차 및 후류 와류 수가 기록된다. 점성 경계층과 박리가 빠진 포텐셜 유동 해법이므로 실속과 점성 항력 계산에는 별도 모델이 필요하다. 방출된 후류가 익형 내부를 가로지르는 경우를 강제로 차단하거나 재연결하는 형상 처리는 현재 구현에 없다.

### 실행 명령

```bash
python3 -m macfluid
python3 -m macfluid dye
python3 -m macfluid airfoil --naca 2412 --chord 0.3 --speed 11 --aoa-start -20 --aoa-end 20 --simulation-time 1 --duration 2 --video-width 1280 --video-height 720
python3 -m macfluid airfoil --solver mac --naca 2412 --chord 0.3 --nx 240 --ny 120 --duration 2
python3 -m macfluid wind-tunnel --body body.csv --speed 11 --nx 240 --ny 120 --duration 2
```

마지막 명령의 `body.csv`는 `x,y` 헤더와 순서대로 이은 세 개 이상의 꼭짓점이 필요하다. GUI에서는 파일 선택 버튼으로 같은 형식을 연다. GUI의 세 모드에서 입력칸에 마우스를 올리면 단위와 기본값을 확인할 수 있다. 에어포일 풍동의 진행률과 취소는 오프라인 계산에 적용되고, 염료 창은 실시간으로 열린다.

### 에어포일 영상에서 흐름 읽기

**흐름 표시**의 기본값 `smoke`는 `smoke.py`의 `SmokeTracers`로 상류의 36개 고정 방출원에서 수동 추적자를 계속 방출한다. 각 해석 스텝 시작의 속도로 다음 위치를 예측하고, 끝의 새 속도장에서 예측 위치의 속도를 읽어 두 속도의 평균으로 최종 위치를 구한다. 한 스텝 중 방출된 입자는 남은 시간만 이동한다. 익형 윤곽과 교차하거나 표시 범위를 벗어난 입자는 제거한다. `streak_segments()`는 같은 위치에서 차례로 나온 인접한 추적자의 현재 위치를 연결해 연맥선(streakline)을 구성한다. 중간 추적자가 사라지거나 연결선이 익형과 교차하면 해당 구간을 건너뛴다. `panel_flow_image()`는 선 안에서 밝기를 보간하고 가장자리를 부드럽게 합성해 연기 띠를 그린다. 띠의 밝기 변화는 추적자와 함께 이동한다. 입자는 속도장에 힘이나 와도를 더하지 않는다. 물리 시간과 재생 시간을 따로 설정해 짧은 이동도 느린 영상으로 볼 수 있다.

대안 `flow`는 순간 유선과 방향 화살표를 그린다. 속력 모드는 기존 벡터 표본을 재사용하고, 와도 모드는 유선을 위해 성긴 속도 표본을 추가로 계산한다. 후류 점은 솔버가 계산한 좌표이며, 주황색은 양의 순환(반시계 방향), 보라색은 음의 순환(시계 방향)이다. 점 크기는 프레임에 보이는 와류 사이의 상대 강도를 나타내고 아주 약한 와류는 생략한다. `none`은 색상장만 남긴다. CLI에서는 `--overlay smoke|flow|none`으로 선택한다. 세 선택지에서 같은 패널·후류 해를 쓴다.

연기 방출 간격은 고정 시드로 조금씩 다르게 한다. 일정한 간격의 입자가 프레임 사이 긴 거리를 이동하면 관찰자가 이웃 입자를 같은 입자로 연결해 흐름이 거꾸로 보일 수 있다. 방출 간격만 바뀌며 입자 속도는 패널 해를 그대로 사용한다.

연기 띠는 인접 추적점에서 접선을 공유하는 3차 에르미트 곡선으로 연결한다. 단조 제한으로 점 사이에서 과도하게 튀는 곡률을 줄이고, 곡선이 익형을 침범하면 안전한 직선 구간을 사용한다. 렌더링에서는 가우시안 가중치로 띠의 가장자리를 부드럽게 합성한다. 추적자 위치와 패널 속도장은 그대로 사용한다.

### 모서리에서 쿠타 조건이 필요한 이유

두 벽 사이에서 유체가 차지하는 각을 $\alpha$, 첫 벽에서 잰 점의 위치각을 $\theta$라 한다. 국소 포텐셜을 $r^\lambda(A\cos\lambda\theta+B\sin\lambda\theta)$로 두고 벽의 비침투 조건 $\partial_\theta\phi=0$을 두 벽에서 만족시키면 $B=0$과 $\lambda=n\pi/\alpha$가 나온다. 속도는 포텐셜의 기울기이므로 첫 모드의 크기는 $r^{\pi/\alpha-1}$에 비례한다. 평면인 $\alpha=\pi$에서는 유한하고, 오목한 직각 $\alpha=\pi/2$에서는 $r$에 비례해 0으로 간다. 볼록한 직각 $\alpha=3\pi/2$에서는 계수가 0이 아닌 한 $r^{-1/3}$로 발산한다. 날카로운 뒷전에서 쿠타 조건은 휘감는 특이 모드를 없애는 방향으로 표면 순환을 선택한다.

### 검토한 대안

비정상 후류 모델에서 뒷전 조건, 순환 보존과 후류 방출을 결합하는 배경은 다음 논문에서 다룬다. [Unsteady aerodynamics and vortex-sheet formation of a two-dimensional airfoil](https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/abs/unsteady-aerodynamics-and-vortexsheet-formation-of-a-twodimensional-airfoil/3AEA38FAEB7F044C661003FD8F367663)

RK1은 도착점에서 얻은 속도로 한 번 역추적한다. RK2는 그 속도로 반 스텝을 이동해 중점 속도를 읽고, 도착점에서 중점 속도로 한 스텝을 이동한다. RK3는 세 번 평가해 궤적의 시간 적분 오차를 더 줄일 수 있다. 보간에 의한 와도 감쇠는 궤적 차수만 올려도 남을 수 있어서 염료 솔버에는 MacCormack 보정과 리미터를 함께 적용했다.

큰 풍동의 압력 투영을 가속하는 방법으로 GPU Metal, 더 효율적인 압력 해법, 그리고 격자 기반 LBM을 검토했다. 현재 코드는 NumPy CPU 계산과 FFmpeg 인코딩을 사용한다. 이번 변경은 에어포일의 물리 모델을 바꿔 격자 전체에서 압력을 반복 계산하는 비용을 줄였다. 사용자 형상의 기존 MAC 해법은 벽과 입출구 조건을 유지한다.

### 개발과 변경의 순서

1. 2D 비압축성 MAC 격자, 닫힌 외벽의 비침투 조건, Jacobi 압력 투영, 염료와 마우스 상호작용의 기준 구현을 만들었다.
2. 격자 샘플링, 염료와 속도 이류, 마우스 입력을 NumPy 배열 연산으로 바꾸어 Python 셀별 이중 루프 비용을 줄였다. 아래 벡터화 장의 단순 `x-dt*u` 추적은 이 단계의 기록이다.
3. 속도와 염료의 이류를 RK2 중점 역추적 및 MacCormack 왕복 보정으로 개선했다. 국소 표본값 리미터와 벽 이탈 fallback을 추가했다. 인위적 와도 구속력은 도입하지 않았다.
4. 오프라인 풍동을 추가했다. 사용자가 지정한 닫힌 2D 외곽선 CSV, NACA 4·5·일부 6계열 익형, 유속과 받음각 스윕, 계산 시간과 영상 재생 시간, 출력 해상도, MP4 및 PNG 프레임을 설정할 수 있다.
   - CSV 좌표와 코드 길이, 풍동 길이는 미터, 자유류 속도는 m/s다. `nx`와 `ny`는 격자 셀 수였으며 비율에 따라 풍동 높이를 결정했다.
   - 처음에는 4자리 NACA를 생성했고, 이후 일반·반전 5자리와 기본 표기의 63–67 계열을 지원했다. 6계열은 평균선 `a=1`을 사용한다.
   - 영상 재생 시간 `duration`과 해석 물리 시간 `simulation-time`을 분리하고 녹화 전 `warmup`을 추가했다. 받음각은 시작값에서 종료값으로 연속적으로 변하며 코드의 ¼ 지점을 축으로 회전한다.
   - 결과를 기본적으로 다운로드 폴더로 내보내고 FFmpeg MP4와 PNG 시퀀스 선택을 마련했다. 진행 표시에는 준비 단계, 프레임, 모의 시간과 스텝 수를 포함했다.
5. 풍동의 별도 MAC 계산 경로는 입구 속도와 출구 기준 압력, 고체 표면 비침투 조건, 압력 켤레기울기 해법을 도입했다. 큰 격자에서 해석 비용이 높아 에어포일 전용 계산 경로를 다시 설계하는 단계로 이어졌다.
6. Tk GUI의 풍동 조건 입력, 항목 도움말, 진행률·스텝·경과시간 표시, 취소와 결과 폴더 열기를 추가했다.
   - 큰 계산에서 정수 퍼센트가 오랫동안 0%로 보이던 표시를 1% 미만의 소수 퍼센트와 스텝 수로 보완했다. GUI 실행 경로와 소규모 영상 출력도 점검했다.
7. 에어포일 전용 해법에 비정상 선형 와류 패널과 이산 후류를 추가했다. 결합 순환과 후류 순환을 함께 풀고, 후류 입자를 이동시킨다. 영상 해상도와 유동장 표본 수를 분리했다. 기존 에어포일 MAC 경로는 `--solver mac`으로 실행한다.
8. GUI의 선택지를 염료, 에어포일 풍동, 사용자 형상 풍동 세 모드로 정리했다. 인자 입력과 파일 선택, 프레임 렌더 진행률을 단일 시작 창에서 제공한다.
9. 에어포일 영상에 순간 유선·방향 화살표와 순환 부호별 후류 점을 추가했다. 속력 색상 변화가 작은 영역에서도 흐름 방향과 후류 위치를 볼 수 있다.
10. 상류 연기 입자와 시간에 따라 이어지는 짧은 이동 궤적을 기본 영상에 추가했다. 입자가 시간에 따라 움직여 익형 주변 흐름을 관찰할 수 있다. 기존 유선·후류 표시는 선택할 수 있다.
11. 연기 방출원을 36개로 늘리고 같은 방출원에서 나온 추적자들을 연속 연기 띠로 표현했다. 약한 밝기 변화가 띠를 따라 이동해 흐름 방향을 보여준다.
12. 연기 띠의 직선 뼈대를 접선이 이어지는 곡선으로 보간하고 띠 가장자리의 번짐을 개선했다.

벡터화 이후에도 염료와 비슷한 격자 크기의 풍동이 느린 이유를 측정했다. 풍동은 매 시간 스텝마다 압력 선형계를 풀고 장애물 마스크를 갱신한다. 앞선 1000 × 1000 시험에서 압력 해법이 한 스텝 시간의 약 93%를 차지했다. 1280 × 720, 코드 길이 0.3 m, 유속 11 m/s, 10.25초 물리 시간 조건에서는 초기 세 스텝만 측정했으며 전체 렌더링 시간을 실제로 확인한 값은 아니다. 이 실험은 영상 픽셀 해상도와 계산 격자 해상도를 분리할 필요를 드러냈다.

### 문서 갱신 규칙

이후 코드의 계산 방식, 경계조건, GUI나 CLI 옵션, 출력 형식, 검증 기준이 바뀌면 이 파일의 「현재 구현」과 변경 순서를 같은 수정에서 갱신한다. 아래 보존본의 당시 설명은 역사 기록으로 유지한다. 유효하지 않은 명령이나 설명을 발견하면 현재 실행 방식으로 고치고 변경 이유를 적는다.

### 현재 검증

- 닫힌 상자의 Taylor–Green 회전장, 벽의 법선 속도, MacCormack 보정 및 리미터를 회귀 테스트로 확인한다.
- 패널 테스트는 대칭 익형의 0° 순환, 회전 중 표면의 상대 법선 속도, 쿠타 잔차, 단계별 후류 방출량 및 켈빈 순환 예산을 확인한다.
- CLI 테스트는 4·5·6계열 예제와 스윕 양 끝의 받음각, 선택한 출력 해상도, 기존 MAC 경로의 압력 영상, 사용자 CSV 및 FFmpeg 디코딩을 확인한다.
- 실제 macOS Tk 이벤트 루프에서 염료 창을 열고 닫았다. 에어포일과 사용자 CSV 모드를 GUI 버튼으로 실행해 각각 160 × 90 PNG 두 장과 완료 상태를 확인했다.
- 연기 표시의 두 시각 속도 보정과 고체 교차 처리를 자동 검증했다. GUI의 기본 `smoke` 설정으로 PNG를 내보냈으며, NACA 2412의 1280 × 720 MP4 72프레임을 디코딩해 연기 입자의 이동과 익형 주변의 휘어진 궤적을 확인했다.
- 연속 연기 띠에서 빠진 추적자를 건너뛰고 익형과 교차하는 연결선을 제외하는지 회귀 테스트로 확인했다. NACA 2412, 11 m/s, 받음각 −20°~+20°의 1280 × 720 MP4 72프레임을 렌더링하고 디코딩했다.
- NACA 2412, 코드 0.30 m, 유속 11 m/s, 받음각 −20°에서 +20°, 준비 0.25초와 녹화 물리 시간 10초 조건에서 80패널로 전체 영상을 생성했다. FFprobe와 FFmpeg로 1280 × 720, 24 FPS, 240프레임, 재생 10초 및 디코딩을 확인했다. 이 실행의 경과 시간은 3분 21초였다. 프레임별 최대 전체 순환 잔차는 약 4.0 × 10⁻¹⁵ m²/s, 최대 표면 법선 속도 잔차는 약 4.1 × 10⁻¹³ m/s였다.

---

## 기존 문서 보존본 — code-flow-walkthrough.md

이 장은 이전 학습 단계의 코드와 설명을 보존한다. 코드를 수정한 뒤 최신 실행 방식은 이 문서 첫머리의 「현재 구현」을 기준으로 확인한다.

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

속도 이류는 운동량 방정식의 `(u . grad)u`를 처리한다. 현재 구현은 각 MAC 면에서 RK2 중점 역추적으로 출발점을 찾고, MacCormack 왕복 보정으로 보간 확산을 줄인다. `u` 면과 `v` 면의 좌표와 배열 크기가 다르므로 두 성분을 각자 자신의 면 격자에서 이류한다.

도착점 `x`에서 역추적에 사용하는 운반 속도장을 `U`라 하고, 시간 간격을 `dt`라 한다. 순방향 예측의 RK2 경로는 다음과 같다.

```text
mid = x - (dt/2) * U(x)
departure = x - dt * U(mid)
predicted(x) = old_field(departure)
```

속도장 `U`는 이류 직전의 `state.u`, `state.v`다. 두 성분의 결과를 `u_next`, `v_next`에 모두 계산할 때까지 원본을 덮어쓰지 않는다. `U(x)`와 `U(mid)`는 해당 물리 좌표에서 MAC 면 속도 두 성분을 보간한 값이다. 출발점을 구한 뒤 `u` 면에는 이전 `u`, `v` 면에는 이전 `v`를 보간한다.

예측값을 같은 운반 속도장으로 `-dt`만큼 다시 이류해 `reversed`를 만든다. 이론상 완벽한 왕복이라면 `reversed`가 원래 `old_field`와 같아야 한다. 코드가 그 차이를 절반만큼 순방향 예측에 더한다.

```text
corrected = predicted + 0.5 * (old_field - reversed)
```

출발점을 감싼 이전 격자의 네 샘플을 기준으로 `corrected`의 최솟값과 최댓값을 제한한다. 이 제한은 새로운 속도 피크나 골이 생기는 것을 막는다. RK2 중간점 또는 끝점이 물리 영역 밖에 있는 경로에는 순방향 예측값을 쓴다. 속도 이류 뒤에는 닫힌 벽 조건과 압력 투영을 적용한다. 이류 보정으로 와도를 강제로 더하지는 않는다. 와도 유지 정도는 별도로 측정해야 한다.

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

염료는 속도장에 영향을 주지 않는 수동 스칼라다. 염료 배열은 셀 중심에 RGB 세 채널로 저장한다. 속도 이류와 같은 RK2 역추적 및 MacCormack 왕복 보정을 셀 중심 좌표에서 수행한다. 출발점에서 RGB 세 값을 이중선형 보간한다.

```text
predicted = previous_dye(departure)
reversed = advect(predicted, -dt, same_velocity)
corrected = predicted + 0.5 * (previous_dye - reversed)
```

각 RGB 채널을 출발점 주변의 이전 염료 네 값 범위 안으로 제한한다. 경로가 도메인 밖으로 나가면 순방향 예측을 사용하고, 음수 농도는 0으로 제한한다. `simulation.step()`은 염료 이류 뒤에 마우스 염료를 주입하고 지수 감쇠를 적용한다. 따라서 화면의 염료 변화만으로 속도 와도 보존을 판정할 수는 없다.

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
- RK2 역추적과 MacCormack 리미터를 이용한 속도 이류
- RK2 역추적과 MacCormack 리미터를 이용한 염료 이류
- Jacobi pressure projection
- 마우스 Gaussian force
- 마우스 Gaussian dye injection
- dye decay
- dye, divergence, speed validation visualization

아직 들어가지 않은 것:

- 점성
- 고체 장애물
- 자유표면
- 부력
- 온도장
- adaptive timestep
- multigrid pressure solver
- BFECC advection
- FLIP/PIC particle coupling

다음 개선 후보에는 CFL 기반 시간 간격 조절, 압력 선형계의 더 빠른 해법, 고체 장애물, 접선 방향 벽 조건이 있다. 와도 보존 성능은 외력을 끈 유동에서 와도와 발산을 시간에 따라 측정해야 한다.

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

---

## 기존 문서 보존본 — core-code-fluid-principles.md

이 장은 이전 학습 단계의 코드와 설명을 보존한다. 코드를 수정한 뒤 최신 실행 방식은 이 문서 첫머리의 「현재 구현」을 기준으로 확인한다.

# 2D MAC Grid Fluid Simulator 핵심 코드와 유체역학 원리

이 문서는 현재 구현된 2D 비압축성 MAC grid 유체 시뮬레이터의 핵심 코드를 함수별로 뽑아 설명한다. 목표는 코드 구조를 읽는 것뿐 아니라, 각 함수가 어떤 유체역학 방정식과 수치해석 절차를 구현하는지 연결해서 이해하는 것이다.

## 1. 전체 시간 스텝

코드 위치: `src/macfluid/simulation.py`

핵심 함수:

```python
def step(
    state: FluidState,  # 현재 압력/속도/염료 배열 묶음
    config: SimConfig,  # 격자 크기, 밀도, 시간 간격, 마우스 세기 같은 설정값
    dt: float,  # 이번 프레임에서 전진할 물리 시간
    mouse_input: MouseInput | None = None,  # 마우스 힘/염료 입력. 없으면 외력 없이 진행
) -> dict[str, float]:
    # 마우스를 누른 동안만 주변 속도장에 외력을 넣는다.
    if mouse_input is not None and mouse_input.pressed:
        apply_mouse_force(...)

    # 외력 이후 벽을 통과하는 속도를 0으로 고정한다.
    apply_boundaries(state, config)

    # 속도장이 자기 자신을 따라 이동하는 velocity advection 단계다.
    advect_velocity(state, config, dt)

    # 이류 후에도 경계가 흔들릴 수 있으므로 다시 벽 조건을 맞춘다.
    apply_boundaries(state, config)

    # 압력 투영 전 현재 속도장의 발산을 계산한다.
    state.divergence[:, :] = compute_divergence(state.u, state.v, config)

    # 압력 Poisson 방정식을 풀고 압력 구배로 속도를 보정한다.
    before, after = project(state, config, dt)

    # 보정된 비압축성 속도장으로 염료를 이동시킨다.
    advect_dye(state, config, dt)

    # 마우스를 누르고 있으면 현재 위치에 새 염료를 추가한다.
    if mouse_input is not None and mouse_input.pressed:
        inject_mouse_dye(...)

    # 오래된 염료가 무한히 쌓이지 않도록 지수 감쇠를 적용한다.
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
# pressure[j, i]: 셀 중심 압력. 속도장을 비압축성으로 보정하기 위한 값이다.
pressure = np.zeros((config.ny, config.nx), dtype=np.float64)

# divergence[j, i]: 셀 중심 발산. 0이면 유입량과 유출량이 같다.
divergence = np.zeros_like(pressure)

# dye[j, i, rgb]: 셀 중심 RGB 염료 농도. 유동을 눈으로 보기 위한 passive scalar다.
dye = np.zeros((config.ny, config.nx, 3), dtype=np.float64)

# u[j, i]: x 방향 속도. 세로 면에 저장되므로 x 방향 크기가 nx+1이다.
u = np.zeros((config.ny, config.nx + 1), dtype=np.float64)

# v[j, i]: y 방향 속도. 가로 면에 저장되므로 y 방향 크기가 ny+1이다.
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
    # 압력/염료/발산은 셀 중심에 있으므로 x,y 모두 반 셀만큼 이동한다.
    return (i + 0.5) * config.dx, (j + 0.5) * config.dy

def u_face_center_xy(config: SimConfig, i: int, j: int) -> tuple[float, float]:
    # u는 세로 면에 있으므로 x는 셀 경계 i*dx, y는 셀 중간 (j+0.5)dy다.
    return i * config.dx, (j + 0.5) * config.dy

def v_face_center_xy(config: SimConfig, i: int, j: int) -> tuple[float, float]:
    # v는 가로 면에 있으므로 x는 셀 중간 (i+0.5)dx, y는 셀 경계 j*dy다.
    return (i + 0.5) * config.dx, j * config.dy
```

이 위치 정의가 중요한 이유는 발산과 압력 구배가 셀의 양쪽 면 값을 자연스럽게 차분할 수 있게 만들기 때문이다. MAC grid는 collocated grid보다 압력-속도 decoupling 문제를 피하기 쉽고, 비압축성 조건을 더 안정적으로 적용할 수 있다.

## 3. 경계조건

코드 위치: `src/macfluid/boundaries.py`

핵심 함수:

```python
def apply_boundaries(...):
    # 왼쪽/오른쪽 벽에서 법선 방향은 x 방향이므로 u를 0으로 둔다.
    u_arr[:, 0] = 0.0
    u_arr[:, -1] = 0.0

    # 아래/위 벽에서 법선 방향은 y 방향이므로 v를 0으로 둔다.
    v_arr[0, :] = 0.0
    v_arr[-1, :] = 0.0
```

닫힌 박스 경계에서 벽을 통과하는 법선 속도를 0으로 만든다.

```text
왼쪽/오른쪽 벽: u = 0
아래/위 벽:     v = 0
```

이는 최소 free-slip에 가까운 경계조건이다. 접선 방향 속도까지 0으로 만드는 no-slip은 아직 구현하지 않았다.

현재 코드는 벽에서 속도를 반사시키지 않는다. 반사 조건은 시각적으로 “튕겨 나가는 느낌”을 만들 수 있지만, 이 프로젝트의 현재 목표는 우선 닫힌 용기 안에서 비압축성 조건을 안정적으로 만족하는 것이다. 그래서 벽의 역할은 법선 유량을 0으로 만들어 유체가 벽을 통과하지 못하게 하는 데 집중한다.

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
    # field는 [j, i] 순서다. ny는 y 방향 크기, nx는 x 방향 크기다.
    ny, nx = field.shape[:2]

    # 보간 위치가 배열 밖으로 나가면 가장자리로 제한한다.
    gx = float(np.clip(gx, 0.0, max(nx - 1.0, 0.0)))
    gy = float(np.clip(gy, 0.0, max(ny - 1.0, 0.0)))

    # i0/j0는 기준 격자점, i1/j1는 오른쪽/위 이웃 격자점이다.
    i0 = int(np.floor(gx))
    j0 = int(np.floor(gy))
    i1 = min(i0 + 1, nx - 1)
    j1 = min(j0 + 1, ny - 1)

    # tx/ty는 기준 격자점에서 얼마나 떨어져 있는지 나타내는 0~1 비율이다.
    tx = gx - i0
    ty = gy - j0

    # NumPy 배열은 [j, i]로 접근하므로 y 인덱스가 먼저 온다.
    a = field[j0, i0]
    b = field[j0, i1]
    c = field[j1, i0]
    d = field[j1, i1]

    # 네 이웃 값을 거리 기반 가중 평균한다.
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
    # 셀 중심 scalar는 x=(i+0.5)dx, y=(j+0.5)dy라서 배열 좌표 변환 때 0.5를 뺀다.
    gx = x / config.dx - 0.5
    gy = y / config.dy - 0.5

def sample_u(u, x, y, config):
    # u는 x=i*dx, y=(j+0.5)dy라서 x에는 0.5 오프셋이 없다.
    gx = x / config.dx
    gy = y / config.dy - 0.5

def sample_v(v, x, y, config):
    # v는 x=(i+0.5)dx, y=j*dy라서 y에는 0.5 오프셋이 없다.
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
    # 오른쪽 u 면 - 왼쪽 u 면이 du/dx, 위쪽 v 면 - 아래쪽 v 면이 dv/dy다.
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
def _pressure_neighbor_count(shape: tuple[int, int]) -> np.ndarray:
    # 닫힌 벽 바깥에는 유체 셀이 없으므로 실제 내부 이웃 개수만 센다.
    # 내부 셀은 4개, 변 경계 셀은 3개, 코너 셀은 2개 이웃을 가진다.
    ny, nx = shape
    count = np.full((ny, nx), 4.0, dtype=np.float64)
    count[:, 0] -= 1.0
    count[:, -1] -= 1.0
    count[0, :] -= 1.0
    count[-1, :] -= 1.0
    return count


def solve_pressure_jacobi(
    pressure: np.ndarray,
    divergence: np.ndarray,
    config: SimConfig,
    dt: float,
    iterations: int | None = None,
) -> None:
    # Jacobi 반복 횟수. 많을수록 발산을 더 줄이지만 계산 시간이 늘어난다.
    count = config.pressure_iterations if iterations is None else iterations

    # 매 투영마다 압력을 0에서 시작해 예측 가능한 보정장을 만든다.
    p_old = np.zeros_like(pressure)
    p_new = np.zeros_like(pressure)

    # rhs는 laplacian(p) = rho/dt * divergence의 우변이다.
    rhs = config.rho / dt * divergence

    # 정사각형 격자에서 h는 dx=dy를 뜻하며, h2는 h^2이다.
    h2 = config.h * config.h
    neighbor_count = _pressure_neighbor_count(pressure.shape)

    for _ in range(count):
        # 모든 셀의 실제 내부 이웃 압력 합을 만든다.
        neighbor_sum = np.zeros_like(pressure)
        neighbor_sum[:, :-1] += p_old[:, 1:]
        neighbor_sum[:, 1:] += p_old[:, :-1]
        neighbor_sum[:-1, :] += p_old[1:, :]
        neighbor_sum[1:, :] += p_old[:-1, :]

        # 내부 셀은 4개 이웃 평균, 경계 셀은 2~3개 이웃 평균으로 압력을 갱신한다.
        # 이 방식은 벽 근처 발산도 압력 방정식에 직접 반영한다.
        p_new[:, :] = (neighbor_sum - h2 * rhs) / neighbor_count

        # 배열 복사 대신 참조 교환으로 다음 반복을 준비한다.
        p_old, p_new = p_new, p_old

    # 최종 압력장을 호출자가 넘긴 pressure 배열에 저장한다.
    pressure[:, :] = p_old

    # 압력은 상수만큼 불확정하므로 평균을 0으로 맞춘다.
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
내부 셀:
p = (p_right + p_left + p_top + p_bottom - h^2 * rhs) / 4

변 경계 셀:
p = (존재하는 내부 이웃 압력 합 - h^2 * rhs) / 3

코너 셀:
p = (존재하는 내부 이웃 압력 합 - h^2 * rhs) / 2
```

현재 구현의 중요한 변화는 경계 압력을 단순히 내부 이웃으로 복사하지 않는다는 점이다. 벽 바깥에는 유체 셀이 없다고 보고, 압력 셀마다 실제로 존재하는 내부 이웃만 Poisson 방정식에 넣는다. 이 finite-volume식 처리는 벽 근처에서 생긴 발산까지 압력 투영이 직접 보정하게 해 준다.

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
    # 내부 u 면에서 오른쪽 셀 압력 - 왼쪽 셀 압력으로 dp/dx를 계산하고 속도에서 뺀다.
    u[:, 1:-1] -= dt / config.rho * (pressure[:, 1:] - pressure[:, :-1]) / config.dx

    # 내부 v 면에서 위쪽 셀 압력 - 아래쪽 셀 압력으로 dp/dy를 계산하고 속도에서 뺀다.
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
    # 압력 투영에 들어가기 전에 닫힌 벽 조건을 만족시킨다.
    apply_boundaries(state, config)

    # 현재 속도장의 발산을 계산하고, 투영 전 최대 발산을 기록한다.
    state.divergence[:, :] = compute_divergence(state.u, state.v, config)
    before = float(np.max(np.abs(state.divergence)))

    # 발산을 줄이는 압력장을 Jacobi 반복으로 구한다.
    solve_pressure_jacobi(state.pressure, state.divergence, config, dt)

    # 압력 구배를 속도에서 빼 비압축성 속도장으로 보정한다.
    subtract_pressure_gradient(state.u, state.v, state.pressure, config, dt)

    # 보정 이후 경계 속도를 다시 고정한다.
    apply_boundaries(state, config)

    # 투영 후 최대 발산을 계산해 보정 효과를 확인한다.
    state.divergence[:, :] = compute_divergence(state.u, state.v, config)
    after = float(np.max(np.abs(state.divergence)))
    return before, after
```

이 함수가 현재 프로그램에서 가장 중요한 물리 검증 지점이다. `before`와 `after`는 압력 투영 전후의 최대 발산을 나타내며, 구현이 잘 작동하면 `after`가 `before`보다 작아진다.

## 8. 속도 이류

코드 위치: `src/macfluid/advection.py`의 `advect_velocity()`.

속도 이류는 다음 부분을 푼다.

```text
∂U/∂t + (U · ∇)U = 0
```

MAC 격자에서는 `u`가 세로 면, `v`가 가로 면에 저장된다. 각 성분의 도착 면 좌표에서 이전 속도장 `U_old=(old_u, old_v)`를 읽어 RK2 중점법으로 출발점을 추정한다.

```text
mid = x - (dt/2) * U_old(x)
departure = x - dt * U_old(mid)
predicted(x) = q_old(departure)
```

여기서 `q`는 해당 면의 `u` 또는 `v` 성분이다. 운반 속도는 양쪽 면의 성분을 보간한 벡터다. 순방향 예측을 같은 운반 속도로 `-dt`만큼 되돌린 결과를 `reversed`라고 하면 MacCormack 보정은 다음과 같다.

```text
corrected = predicted + 0.5 * (q_old - reversed)
```

보정값은 순방향 출발점을 감싼 이전 격자 샘플 네 값의 범위로 제한한다. 경계 밖을 지나는 경로는 예측값으로 되돌린다. 이후 벽의 법선 속도를 0으로 하고 압력 투영으로 발산을 줄인다. RK2는 경로 추정 오차를, MacCormack은 왕복 보간 오차를 줄이지만 와도 보존을 정확히 보장하지 않는다.

## 9. 염료 이류

코드 위치: `src/macfluid/advection.py`의 `advect_dye()`.

염료는 셀 중심 RGB 수동 스칼라다. 속도 이류와 같은 RK2 역추적, MacCormack 보정, 경계 경로 처리로 이동한다. `sample_scalar_many()`가 셀 중심의 이전 염료를 출발점에서 읽는다. 리미터는 RGB 채널마다 이전 샘플 네 값의 범위를 적용한다. 염료 농도는 0 이상으로 제한된다.

```text
∂C/∂t + U · ∇C = 0
```

이 식은 이류 단계의 농도 수송을 뜻한다. 한 스텝 전체에는 염료 주입과 지수 감쇠도 추가된다.

## 10. 마우스 힘

코드 위치: `src/macfluid/interaction.py`

핵심 함수:

```python
def apply_mouse_force(
    state: FluidState,        # 수정할 유체 상태
    config: SimConfig,        # 격자와 제한 설정
    mouse_pos: np.ndarray,    # 마우스 위치 [x, y]
    mouse_velocity: np.ndarray,  # 마우스 속도 [vx, vy]
    radius: float,            # 힘이 퍼지는 반경
    strength: float,          # 힘의 세기
    dt: float,                # 시간 간격
) -> None:
    pos = np.asarray(mouse_pos, dtype=np.float64)

    # 너무 큰 마우스 속도는 제한해 비정상적인 외력 폭발을 막는다.
    velocity = _clamped_mouse_velocity(config, mouse_velocity)

    # 3*radius 밖의 가우시안 영향은 매우 작으므로 계산하지 않는다.
    cutoff_sq = (3.0 * radius) ** 2

    # u 면에는 마우스 속도의 x 성분만 더한다.
    u_xs = np.arange(config.nx + 1, dtype=np.float64) * config.dx
    u_ys = (np.arange(config.ny, dtype=np.float64) + 0.5) * config.dy
    u_x, u_y = np.meshgrid(u_xs, u_ys)
    u_dist_sq = (u_x - pos[0]) ** 2 + (u_y - pos[1]) ** 2
    u_mask = u_dist_sq <= cutoff_sq
    state.u[u_mask] += strength * velocity[0] * _weight_many(u_dist_sq[u_mask], radius) * dt

    # v 면에는 마우스 속도의 y 성분만 더한다.
    v_xs = (np.arange(config.nx, dtype=np.float64) + 0.5) * config.dx
    v_ys = np.arange(config.ny + 1, dtype=np.float64) * config.dy
    v_x, v_y = np.meshgrid(v_xs, v_ys)
    v_dist_sq = (v_x - pos[0]) ** 2 + (v_y - pos[1]) ** 2
    v_mask = v_dist_sq <= cutoff_sq
    state.v[v_mask] += strength * velocity[1] * _weight_many(v_dist_sq[v_mask], radius) * dt

    # 외력 이후 벽을 통과하는 속도가 남지 않도록 경계조건을 적용한다.
    apply_boundaries(state, config)
```

마우스 이동 속도를 외력처럼 속도장에 더한다.

```text
du/dt = f
u_new = u_old + dt * f
```

힘은 마우스 위치 주변에 Gaussian weight로 분포된다.

```python
def _weight_many(distance_sq: np.ndarray, radius: float) -> np.ndarray:
    # distance_sq가 커질수록 0에 가까워지는 가우시안 감쇠 함수를 배열 전체에 적용한다.
    return np.exp(-distance_sq / (2.0 * radius * radius))
```

즉 마우스 중심에서 가장 강하고, 멀어질수록 부드럽게 약해진다. cutoff는 `3 * radius`로 두어 멀리 떨어진 격자까지 불필요하게 계산하지 않는다.

`_clamped_mouse_velocity()`는 너무 큰 마우스 속도 입력으로 수치적으로 비정상적인 폭발이 생기는 것을 막는다. 현재 코드는 `u_mask`, `v_mask`로 영향 반경 안의 면만 골라 NumPy 배열 연산으로 더하므로, 예전 Python 루프보다 인터랙티브 속도가 훨씬 빠르다.

## 11. 마우스 염료 주입

코드 위치: `src/macfluid/interaction.py`

핵심 함수:

```python
def inject_mouse_dye(
    state: FluidState,      # 염료장을 수정할 유체 상태
    config: SimConfig,      # 격자와 염료 상한 설정
    mouse_pos: np.ndarray,  # 마우스 위치 [x, y]
    color: np.ndarray,      # 주입할 RGB 색상 [r, g, b]
    radius: float,          # 염료가 퍼지는 반경
    rate: float,            # 단위 시간당 주입량
    dt: float,              # 시간 간격
) -> None:
    pos = np.asarray(mouse_pos, dtype=np.float64)
    rgb = np.asarray(color, dtype=np.float64)

    # 3*radius 밖의 셀은 영향이 작아 순회하지 않는다.
    cutoff_sq = (3.0 * radius) ** 2

    # 염료는 셀 중심 scalar라서 물리 좌표를 셀 중심 배열 좌표로 바꿀 때 0.5를 뺀다.
    i_min = max(0, int(np.floor((pos[0] - 3.0 * radius) / config.dx - 0.5)))
    i_max = min(config.nx - 1, int(np.ceil((pos[0] + 3.0 * radius) / config.dx - 0.5)))
    j_min = max(0, int(np.floor((pos[1] - 3.0 * radius) / config.dy - 0.5)))
    j_max = min(config.ny - 1, int(np.ceil((pos[1] + 3.0 * radius) / config.dy - 0.5)))

    # 좁힌 인덱스 범위의 셀 중심 좌표장을 만든다.
    xs = (np.arange(i_min, i_max + 1, dtype=np.float64) + 0.5) * config.dx
    ys = (np.arange(j_min, j_max + 1, dtype=np.float64) + 0.5) * config.dy
    x, y = np.meshgrid(xs, ys)

    # 실제 영향 반경 안의 셀에만 RGB 염료 source를 더한다.
    dist_sq = (x - pos[0]) ** 2 + (y - pos[1]) ** 2
    mask = dist_sq <= cutoff_sq
    weights = _weight_many(dist_sq, radius)
    state.dye[j_min : j_max + 1, i_min : i_max + 1] += (
        rate * weights[:, :, None] * mask[:, :, None] * rgb[None, None, :] * dt
    )

    # 농도 값을 0~max_dye_value로 제한해 렌더링 포화와 수치 폭주를 막는다.
    np.clip(state.dye, 0.0, config.max_dye_value, out=state.dye)
```

염료 주입은 물리적으로는 scalar source term에 해당한다.

```text
dC/dt + u . grad C = S
```

여기서 `S`가 마우스 위치 주변의 Gaussian source다.

속도 힘과 달리 염료는 셀 중심 scalar이므로 먼저 cell index 범위를 좁힌다. 그 다음 좁은 영역 안에서 좌표장, 거리장, 마스크, 가중치를 한 번에 계산한다. 마지막의 `np.clip()`은 색 값이 과도하게 커지는 것을 막는다.

## 12. 렌더링

코드 위치: `src/macfluid/render.py`

핵심 함수:

```python
def render_dye(dye: np.ndarray, exposure: float = 1.5) -> np.ndarray:
    # 음수 농도는 제거하고, 큰 농도는 tone mapping으로 부드럽게 압축한다.
    image = 1.0 - np.exp(-exposure * np.maximum(dye, 0.0))
    image = np.clip(image, 0.0, 1.0)

    # 시뮬레이션은 y-up, 이미지는 top-row-first이므로 위아래를 뒤집는다.
    image = np.flipud(image)

    # 화면/PNG에 바로 쓸 수 있는 0~255 uint8 RGB 배열로 변환한다.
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
RK2 + MacCormack limited velocity advection
RK2 + MacCormack limited dye advection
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
BFECC
vorticity confinement
```

따라서 이 코드는 “상호작용 가능한 2D 비압축성 smoke/dye simulator의 최소 고품질 기반”으로 보는 것이 정확하다. 시각적 소용돌이는 이류와 마우스 힘에서 생기지만, 실제 난류 모델이나 인공 와도 보강력은 없다. 현재 방식의 와도 보존 성능은 실험으로 확인해야 한다.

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

이 세 가지를 유지하면서 현재의 RK2·MacCormack 이류 오차와 와도 감소를 측정할 수 있다. 압력 해법을 개선할 때도 같은 기준으로 발산을 확인한다.

---

## 기존 문서 보존본 — vectorization-optimization.md

이 장은 이전 학습 단계의 코드와 설명을 보존한다. 코드를 수정한 뒤 최신 실행 방식은 이 문서 첫머리의 「현재 구현」을 기준으로 확인한다.

# NumPy 벡터화를 이용한 인터랙티브 CFD 속도 최적화 설명

이 문서는 `python -m macfluid.interactive`로 유체를 직접 휘저을 때 프레임 속도가 느렸던 문제를 어떻게 최적화했는지 설명한다.

이 문서의 이류 코드와 `prev_x = x - dt * velocity` 식은 NumPy 벡터화 당시의 1차 역추적 구현 기록이다. 현재 실행 코드는 RK2 중점 역추적과 MacCormack 보정 및 리미터를 사용한다. 현재 수치 흐름은 `아래 「실행 흐름 원본」 8·13절을 따른다.

이번 최적화의 핵심은 GPU를 바로 도입하기 전에, 먼저 Python 이중 반복문을 NumPy 벡터 연산으로 바꾼 것이다. 물리 모델은 그대로 유지했다. 바뀐 것은 “같은 계산을 어떤 실행 방식으로 수행하느냐”다.

최적화 대상 파일은 다음 세 개다.

- `src/macfluid/sampling.py`
- `src/macfluid/advection.py`
- `src/macfluid/interaction.py`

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
cd /path/to/MAC_Grid_2D_CFD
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
