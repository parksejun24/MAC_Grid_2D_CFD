# 2D MAC Grid CFD

Python과 NumPy로 구현한 2D 유동 시뮬레이터다. 하나의 GUI에서 세 가지 모드를 실행할 수 있다.

| 모드 | 해석 방식 | 관찰 대상 |
|---|---|---|
| 염료로 보기 | 닫힌 상자의 MAC 격자, RK2 역추적과 MacCormack 보정 | 마우스로 주입한 염료가 이동하는 모습 |
| 에어포일 풍동 | 비정상 와류 패널법, 뒷전 후류 와류 | NACA 익형의 받음각 변화, 연기 띠와 후류 |
| 사용자 형상 풍동 | 개방형 MAC 격자와 압력 투영 | CSV 외곽선으로 지정한 시험체 및 풍동 벽의 영향 |

## 설치와 실행

Python 3.10 이상과 NumPy가 필요하다. GUI를 사용하려면 Python에 Tkinter가 있어야 한다. MP4 출력에는 H.264 인코딩을 지원하는 FFmpeg가 필요하다.

```bash
python3 -m pip install -e .
python3 -m macfluid
```

해석 방법, 코드 흐름, 검증과 개발 이력은 [통합 코드 리뷰와 유체역학 개념](docs/code-review-and-fluid-concepts.md)에 정리했다.

## Scope

Interactive dye solver:

- Row-major `[j, i]` MAC grid arrays.
- Closed-wall normal velocity boundaries.
- Bilinear sampling for cell and face fields.
- Divergence, Jacobi pressure solve, and pressure projection.
- Semi-Lagrangian dye and velocity advection with RK2 midpoint tracing, MacCormack correction, and local value limiting.
- Deterministic mouse force and dye injection APIs.
- Headless dye renderer.

The dye solver uses a closed box. The [offline wind tunnel](#오프라인-풍동) adds open flow and solid obstacles.

The advection step predicts from the previous field, traces the prediction back, and adds half of the round-trip difference as a correction. The corrected value stays within the four original samples around the departure point. Traces that leave the closed domain use the initial prediction. Pressure projection follows velocity advection. This scheme reduces numerical diffusion, but it does not guarantee exact vorticity conservation.

## Commands

```bash
python -m pip install -e '.[test]'
python -m pytest -q
python -m macfluid.render --steps 10 --out smoke.png
python -m macfluid.interactive
```

The renderer writes a PNG file without requiring a display server.

## Advection validation

`python -m pytest` checks RK2 trajectories in both time directions, the
MacCormack correction and per-channel limiter, and the wall fallback.
The unforced Taylor–Green test runs 100 steps on a 32 × 32 grid with
`dt=0.01` and the same pressure projection for both advection methods.
It requires the upgraded relative L2 vorticity error to be below 90% of the
original error, enstrophy and peak absolute vorticity to stay within 90–102%
of their initial values, and the final projection to remove more than 90%
of the maximum absolute divergence while preserving zero normal wall velocity.

## Interactive Viewer

```bash
python -m macfluid.interactive
```

- Drag with the left mouse button to inject velocity and dye.
- Press `space` to clear the simulation.
- Press `s` to save the current dye image to `artifacts/interactive-screenshot.png`.
- Press `q` or `esc` to quit.

Useful options:

```bash
python -m macfluid.interactive --nx 96 --ny 96 --scale 6 --pressure-iterations 220
```

The interactive viewer uses Python's standard `tkinter` window toolkit, so it does not add a runtime dependency beyond NumPy.

## 오프라인 풍동

```bash
python3 -m macfluid gui
```

GUI 오른쪽 위에서 **염료로 보기**, **에어포일 풍동**, **사용자 형상 풍동** 중 하나를 선택한다. 염료 모드는 **염료 창 열기**로 실행한다. 두 풍동 모드는 조건과 영상 크기를 입력하고 **렌더링**을 눌러 실행한다. 창에서 진행률을 확인하거나 작업을 취소할 수 있다. 저장이 끝나면 **결과 폴더 열기**를 누른다.

입력칸이나 항목 이름에 마우스를 잠시 올리면 의미, 단위, 기본값을 확인할 수 있다.

`dye`는 기존 Tkinter 염료 뷰어를 연다. `wind-tunnel`과 `airfoil`은 터미널에서 직접 실행할 수 있다. MP4는 로컬의 H.264 인코더가 포함된 FFmpeg를 사용한다. PNG 형식을 선택하면 FFmpeg 없이 PNG 시퀀스를 얻는다.

### 사용자 시험체

시험체는 하나의 단순한 닫힌 **2D 외곽선 CSV**로 넣는다. 첫 행은 `x,y`다. 꼭짓점을 외곽선을 따라 순서대로 적는다. 좌표는 풍동 왼쪽 아래를 원점으로 하는 미터 단위다. 마지막 꼭짓점과 첫 꼭짓점은 자동으로 연결한다. 다음 내용을 `body.csv`로 저장하면 사각형 시험체가 된다.

```csv
x,y
3.0,2.0
4.0,2.0
4.0,3.0
3.0,3.0
```

```bash
python3 -m macfluid wind-tunnel --speed 2 --body body.csv \
  --length 10 --nx 240 --ny 120 --field speed \
  --duration 6 --fps 24 --video-width 1200 --video-height 600
```

`--body`를 생략하면 빈 시험부다. 시험체는 모든 외벽에서 최소 한 셀 이상 떨어져야 한다. 셀은 정사각형이며 풍동 높이는 `length × ny / nx`로 결정된다.

### NACA 에어포일

```bash
python3 -m macfluid airfoil --naca 2412 --chord 0.3 --speed 2 \
  --aoa-start=-5 --aoa-end=15 --field speed --overlay smoke \
  --warmup 1 --simulation-time 3 --duration 6 --fps 24 \
  --panels 80 --sample-width 240 --video-width 1200 --video-height 600
```

`--naca`와 미터 단위 `--chord`로 단면이 생성된다. 단면은 ¼ 코드에서 회전하며 양의 받음각은 앞전이 올라가는 방향이다. 시작각에서 흐름을 먼저 계산한 다음 종료각까지 연속으로 스윕한다. 두 각을 같은 값으로 주면 고정각 실험이 된다.

기본 에어포일 솔버는 표면 패널과 후류 와류만 시간 적분한다. 쿠타 조건과 켈빈 순환 보존을 적용하고, 저장할 프레임에서 속력 또는 와도를 표본화한다. `--panels`는 해석 표면의 분할 수다. `--sample-width`는 영상용 물리량 표본 수이며, 표본은 지정한 출력 해상도로 보간한다. `--length`와 `--height`는 외부 유동의 표시 범위를 정한다. 기본 길이는 코드의 10배이고 높이는 영상 종횡비를 따른다. 이 모드는 벽이 없는 외부 유동을 가정한다. 기존 격자 기반 에어포일 계산과 압력 영상은 CLI의 `--solver mac`으로 실행한다.

NACA 4자리, 일반·반전 5자리, NACA 63–67 계열의 기본 표기(`65-018` 등)를 지원한다. 6계열은 표준 평균선 `a=1`을 사용한다. 6A와 아래 첨자 표기는 지원 범위 밖이다. [PDAS의 NACA 좌표 계산 자료](https://www.pdas.com/naca456.html)

에어포일의 **흐름 표시** 기본값 `smoke`는 상류 36개 방출점에서 나온 수동 추적자를 속도장으로 이동시키고, 방출점별로 부드러운 곡선을 이어 연기 띠를 만든다. 빠른 흐름을 느리게 보려면 유동 계산 시간을 영상 재생 시간보다 짧게 설정한다. `flow`는 순간 유선, 방향 화살표와 후류 와류를 표시하며 주황색은 반시계 방향, 보라색은 시계 방향이다. `none`은 색상장만 보여준다. CLI에서는 `--overlay smoke|flow|none`으로 선택한다.

### 설정과 결과

| 옵션 | 의미 |
|---|---|
| `--speed` | 입구 유속, m/s |
| `--nx`, `--ny`, `--length` | MAC 계산 격자와 풍동 물리 크기 |
| `--panels`, `--sample-width`, `--height` | 패널 개수, 영상용 물리량 표본 수, 외부 유동 표시 높이 |
| `--warmup`, `--simulation-time` | 녹화 전 준비 시간과 녹화 구간의 물리 시간, 초 |
| `--duration`, `--fps` | 영상 재생 시간과 FPS. 물리 시간과 독립 |
| `--video-width`, `--video-height` | 출력 픽셀 크기. MP4는 둘 다 짝수 |
| `--field`, `--color-limit` | 배경 색상장과 고정 색상 범위. 패널은 속력·와도, MAC 풍동은 압력도 지원 |
| `--dt`, `--cfl`, `--pressure-iterations` | 해석 시간 간격 상한, 이동 거리 상한, 압력 반복 횟수 |

결과는 기본으로 `~/Downloads/macfluid-모드-실행시각/` 아래에 저장한다. 다른 위치를 고르려면 `--output 경로`를 쓴다. 준비 계산과 프레임 계산 중에는 진행률, 모의 시간, 완료한 계산 스텝을 표시한다. GUI에서는 실제 경과 시간도 볼 수 있다. 저장이 끝나면 진행률이 100%가 된다.

결과 폴더에는 `flow.mp4` 또는 `frames/`, `final.png`, `telemetry.csv`, `settings.json`이 들어간다. 형상이 있으면 0° 외곽선 `body.csv`도 저장한다. MAC 기록에는 입출구 유량과 압력 투영 전후 발산이 들어간다. 패널 기록에는 익형과 후류의 순환 및 경계조건 잔차가 들어가고, 마지막 후류 와류의 좌표와 순환은 `wake.csv`에 기록한다. `--output`을 직접 지정할 때는 새 폴더 이름을 쓴다.

MAC 풍동은 입구 속도와 출구 기준 압력을 고정한다. 압력은 대각 전처리 켤레기울기법으로 풀며, `--pressure-iterations`는 반복 상한이다. 격자가 크거나 상한이 작으면 CSV에서 입출구 유량 차이와 투영 후 발산을 확인한다.

두 풍동 해석은 비점성이다. MAC 풍동의 벽은 미끄럼 조건이고 시험체를 격자 셀로 근사한다. 패널 모델은 뒷전 후류를 근사하며, 점성 경계층, 박리 및 실속을 해석하려면 별도 모델과 검증이 필요하다.
