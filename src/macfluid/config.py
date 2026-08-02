from __future__ import annotations

from dataclasses import dataclass
from math import isclose


@dataclass(frozen=True)
class SimConfig:
    """시뮬레이션 전체에서 공유하는 물리/수치 설정값.

    이 객체는 한 번 만든 뒤 바뀌지 않도록 `frozen=True`로 둔다.
    격자 크기, 물리 영역 크기, 밀도, 시간 간격처럼 모든 계산식이
    의존하는 값이 중간에 바뀌면 배열 크기와 수식이 서로 어긋날 수 있다.
    """

    # nx, ny: x/y 방향 셀 개수. 압력/염료/발산 배열은 이 크기를 갖는다.
    nx: int = 128
    ny: int = 128

    # width, height: 시뮬레이션 박스의 실제 물리 크기. 기본값은 1x1 정사각형 영역이다.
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

    # max_force_speed: 너무 빠른 마우스 이동이 수치적으로 과한 힘을 만들지 않도록 제한한다.
    max_force_speed: float = 30.0

    # max_dye_value: 염료 누적값이 무한히 커져 렌더링이 포화되는 것을 막는 상한이다.
    max_dye_value: float = 20.0

    def __post_init__(self) -> None:
        """설정값이 수치해석 전제와 맞는지 시작 시점에 검증한다."""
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
        """x 방향 셀 하나의 물리적 폭."""
        return self.width / self.nx

    @property
    def dy(self) -> float:
        """y 방향 셀 하나의 물리적 높이."""
        return self.height / self.ny

    @property
    def h(self) -> float:
        """정사각형 격자에서 dx와 dy를 대표하는 격자 간격."""
        return self.dx
