from __future__ import annotations

import argparse
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import SimConfig
from .grid import screen_to_world
from .interaction import MouseInput
from .render import render_dye, write_png
from .simulation import step
from .state import FluidState, make_state


@dataclass
class PointerState:
    """마우스의 현재/이전 위치를 저장해 물리 좌표 속도를 계산하는 상태."""

    # pressed: 왼쪽 버튼을 누르고 있는 동안 True다.
    pressed: bool = False

    # x/y: 현재 화면 좌표. Tkinter 화면 좌표는 왼쪽 위가 원점이다.
    x: float = 0.0
    y: float = 0.0

    # prev_x/prev_y: 직전 프레임의 화면 좌표. 현재 좌표와의 차이로 마우스 속도를 만든다.
    prev_x: float = 0.0
    prev_y: float = 0.0

    # has_previous: 첫 입력 전에는 이전 좌표가 없으므로 속도를 0으로 처리하기 위한 플래그다.
    has_previous: bool = False


class InteractiveApp:
    """Tkinter 창에서 직접 마우스로 염료와 속도장을 주입하는 간단한 뷰어."""

    def __init__(
        self,
        root: tk.Tk,
        state: FluidState,
        config: SimConfig,
        *,
        scale: int,
        fps: int,
        substeps: int,
        exposure: float,
        dye_color: np.ndarray,
        screenshot_path: Path,
    ) -> None:
        self.root = root
        self.state = state
        self.config = config
        self.scale = scale
        self.fps = fps
        self.substeps = substeps
        self.exposure = exposure
        self.dye_color = dye_color
        self.screenshot_path = screenshot_path

        # 시뮬레이션 격자 해상도에 scale을 곱해 실제 창 픽셀 크기를 정한다.
        self.canvas_width = config.nx * scale
        self.canvas_height = config.ny * scale
        self.pointer = PointerState()
        self.last_time = time.perf_counter()
        self.frame_index = 0
        self.telemetry: dict[str, float] = {
            "projection_before": 0.0,
            "projection_after": 0.0,
        }

        self.root.title("MAC Grid 2D CFD - drag to stir")
        self.canvas = tk.Canvas(
            root,
            width=self.canvas_width,
            height=self.canvas_height,
            highlightthickness=0,
            bg="black",
        )
        self.canvas.pack()
        self.photo: tk.PhotoImage | None = None
        self.image_id = self.canvas.create_image(0, 0, anchor=tk.NW)

        # 화면 아래 상태줄에는 프레임 번호와 압력 투영 전후 발산을 표시한다.
        self.status = tk.StringVar(value="drag with left mouse button")
        self.status_label = tk.Label(root, textvariable=self.status, anchor="w")
        self.status_label.pack(fill=tk.X)

        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_motion)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Motion>", self._on_motion)
        self.root.bind("<space>", self._clear)
        self.root.bind("s", self._save_screenshot)
        self.root.bind("q", lambda _event: self.root.destroy())
        self.root.bind("<Escape>", lambda _event: self.root.destroy())

    def _on_press(self, event: tk.Event) -> None:
        """왼쪽 버튼을 누른 순간부터 힘과 염료 주입을 시작한다."""
        self.pointer.pressed = True
        self.pointer.x = self.pointer.prev_x = float(event.x)
        self.pointer.y = self.pointer.prev_y = float(event.y)
        self.pointer.has_previous = True

    def _on_motion(self, event: tk.Event) -> None:
        """마우스가 움직일 때 현재 화면 좌표를 갱신한다."""
        self.pointer.x = float(event.x)
        self.pointer.y = float(event.y)

    def _on_release(self, event: tk.Event) -> None:
        """왼쪽 버튼을 떼면 더 이상 외력/염료를 넣지 않는다."""
        self.pointer.pressed = False
        self.pointer.x = float(event.x)
        self.pointer.y = float(event.y)
        self.pointer.has_previous = False

    def _clear(self, _event: tk.Event) -> None:
        """스페이스바로 유체 상태를 0으로 초기화한다."""
        self.state.pressure.fill(0.0)
        self.state.divergence.fill(0.0)
        self.state.dye.fill(0.0)
        self.state.u.fill(0.0)
        self.state.v.fill(0.0)
        self.state.dye_next.fill(0.0)
        self.state.u_next.fill(0.0)
        self.state.v_next.fill(0.0)

    def _save_screenshot(self, _event: tk.Event) -> None:
        """현재 염료장을 PNG 파일로 저장한다."""
        self.screenshot_path.parent.mkdir(parents=True, exist_ok=True)
        write_png(self.screenshot_path, render_dye(self.state.dye, exposure=self.exposure))
        self.status.set(f"saved {self.screenshot_path}")

    def _mouse_input(self, dt: float) -> MouseInput | None:
        """화면 마우스 좌표를 물리 좌표/속도로 변환해 시뮬레이션 입력을 만든다."""
        if not self.pointer.pressed or not self.pointer.has_previous:
            return None

        x, y = screen_to_world(
            self.config,
            self.pointer.x,
            self.pointer.y,
            self.canvas_width,
            self.canvas_height,
        )
        prev_x, prev_y = screen_to_world(
            self.config,
            self.pointer.prev_x,
            self.pointer.prev_y,
            self.canvas_width,
            self.canvas_height,
        )

        # 물리 좌표 차이를 dt로 나누면 마우스가 유체에 전달할 속도 벡터가 된다.
        safe_dt = max(dt, 1e-6)
        velocity = np.array([(x - prev_x) / safe_dt, (y - prev_y) / safe_dt], dtype=np.float64)
        return MouseInput(
            pressed=True,
            position=np.array([x, y], dtype=np.float64),
            velocity=velocity,
            color=self.dye_color,
        )

    def _image_to_photo(self, image: np.ndarray) -> tk.PhotoImage:
        """NumPy RGB 이미지를 Tkinter PhotoImage로 변환한다.

        Pillow 의존성을 추가하지 않기 위해 Tk가 직접 읽을 수 있는 PPM 데이터를 사용한다.
        일부 Anaconda/Tk 조합은 base64로 감싼 PPM을 인식하지 못하므로 원본 바이트를 먼저
        시도하고, 실패하면 느리지만 호환성이 높은 `put()` 방식으로 한 행씩 채운다.
        """
        height, width, _ = image.shape
        header = f"P6 {width} {height} 255\n".encode("ascii")
        try:
            return tk.PhotoImage(data=header + image.tobytes(), format="PPM")
        except tk.TclError:
            photo = tk.PhotoImage(width=width, height=height)
            for y in range(height):
                row = " ".join(f"#{r:02x}{g:02x}{b:02x}" for r, g, b in image[y])
                photo.put("{" + row + "}", to=(0, y))
            return photo

    def _draw(self) -> None:
        """현재 염료장을 확대해 캔버스에 그린다."""
        image = render_dye(self.state.dye, exposure=self.exposure)
        if self.scale != 1:
            image = np.repeat(np.repeat(image, self.scale, axis=0), self.scale, axis=1)
        self.photo = self._image_to_photo(image)
        self.canvas.itemconfigure(self.image_id, image=self.photo)

    def tick(self) -> None:
        """한 화면 프레임 동안 여러 시뮬레이션 substep을 진행하고 다시 예약한다."""
        now = time.perf_counter()
        frame_dt = min(now - self.last_time, 0.05)
        self.last_time = now

        # 프레임이 느려져도 한 번에 너무 큰 dt가 들어가지 않도록 substep으로 나눈다.
        local_dt = frame_dt / max(self.substeps, 1)
        for _ in range(max(self.substeps, 1)):
            mouse = self._mouse_input(local_dt)
            self.telemetry = step(self.state, self.config, local_dt, mouse)

            # 다음 substep에서는 현재 위치가 이전 위치가 된다.
            self.pointer.prev_x = self.pointer.x
            self.pointer.prev_y = self.pointer.y
            self.pointer.has_previous = self.pointer.pressed

        self.frame_index += 1
        self._draw()
        self.status.set(
            "drag: stir/inject | space: clear | s: save | q/esc: quit | "
            f"frame {self.frame_index} | div "
            f"{self.telemetry['projection_before']:.2e} -> {self.telemetry['projection_after']:.2e}"
        )
        self.root.after(max(1, int(1000 / self.fps)), self.tick)


def main(argv: list[str] | None = None) -> int:
    """인터랙티브 CFD 뷰어의 명령행 진입점."""
    parser = argparse.ArgumentParser(description="Interactive 2D MAC grid fluid viewer")
    parser.add_argument("--nx", type=int, default=96)
    parser.add_argument("--ny", type=int, default=96)
    parser.add_argument("--scale", type=int, default=6)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--substeps", type=int, default=1)
    parser.add_argument("--pressure-iterations", type=int, default=220)
    parser.add_argument("--mouse-strength", type=float, default=7.0)
    parser.add_argument("--dye-rate", type=float, default=4.0)
    parser.add_argument("--exposure", type=float, default=1.8)
    parser.add_argument("--screenshot", type=Path, default=Path("artifacts/interactive-screenshot.png"))
    args = parser.parse_args(argv)

    config = SimConfig(
        nx=args.nx,
        ny=args.ny,
        pressure_iterations=args.pressure_iterations,
        mouse_strength=args.mouse_strength,
        dye_rate=args.dye_rate,
    )
    state = make_state(config)
    root = tk.Tk()
    app = InteractiveApp(
        root,
        state,
        config,
        scale=args.scale,
        fps=args.fps,
        substeps=args.substeps,
        exposure=args.exposure,
        dye_color=np.array([0.1, 0.7, 1.0], dtype=np.float64),
        screenshot_path=args.screenshot,
    )
    app._draw()
    root.after(0, app.tick)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
