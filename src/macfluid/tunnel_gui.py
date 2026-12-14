"""Tkinter launcher for dye and the two offline wind tunnel modes."""
from __future__ import annotations

import argparse
import queue
import re
import signal
import subprocess
import sys
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from time import monotonic
from tkinter import filedialog, messagebox, ttk


_COMMON = (
    "speed", "length", "warmup", "simulation-time", "duration", "fps",
    "video-width", "video-height", "field", "format", "output", "dt", "color-limit",
)
_GRID = ("nx", "ny", "cfl", "pressure-iterations")
_MODE_OPTIONS = {"wind-tunnel": ("body",), "airfoil": ("naca", "chord", "aoa-start", "aoa-end")}
_PANEL = ("panels", "sample-width", "height", "overlay")
_DYE = ("nx", "ny", "scale", "fps", "substeps", "pressure-iterations", "mouse-strength", "dye-rate", "exposure", "screenshot")
_LABELS = {"dye": "염료로 보기", "airfoil": "에어포일 풍동", "wind-tunnel": "사용자 형상 풍동"}
_PROGRESS = re.compile(r"^\[[#-]+\]\s+(\d+(?:\.\d+)?)%\s+(.+)$")
_FIELD_HELP = {
    "naca": "단면을 정하는 NACA 번호입니다. 예: 2412, 23012, 65-018.",
    "chord": "에어포일 앞전부터 뒷전까지의 길이입니다. 미터 단위이며, 0.30은 30 cm입니다.",
    "aoa-start": "녹화 시작 시 받음각입니다. 단위는 도(°)이며, 양수는 앞전이 위로 향합니다. 빈칸은 −5°입니다.",
    "aoa-end": "녹화 종료 시 받음각입니다. 단위는 도(°)입니다. 시작각과 같으면 고정각입니다. 빈칸은 15°입니다.",
    "body": "시험체 외곽선 CSV입니다. 첫 줄은 x,y이고, 풍동 왼쪽 아래를 원점으로 미터 단위의 꼭짓점을 "
            "외곽선을 따라 적습니다. 빈칸은 시험체 없는 풍동입니다.",
    "speed": "입구에서 들어오는 공기의 속도입니다. 단위는 m/s입니다. 빈칸은 1 m/s입니다.",
    "length": "가로 표시·계산 범위입니다. 단위는 m입니다. 사용자 형상 풍동은 벽이 있는 영역이며 빈칸은 10 m입니다. 에어포일은 외부 유동을 보는 범위이며 빈칸은 코드 길이의 10배입니다.",
    "nx": "사용자 형상 풍동의 가로 계산 셀 수입니다. 빈칸은 160개입니다. 영상 픽셀 수는 영상 너비에서 따로 정합니다.",
    "ny": "사용자 형상 풍동의 세로 계산 셀 수입니다. 빈칸은 80개입니다. 풍동 높이는 풍동 길이 × Ny ÷ Nx입니다.",
    "warmup": "녹화 전에 시작 받음각에서 먼저 계산하는 물리 시간입니다. 초 단위이며, 빈칸은 0.25초입니다.",
    "simulation-time": "녹화할 유동의 물리 시간입니다. 초 단위입니다. 에어포일은 이 시간 동안 시작각부터 "
                       "종료각까지 회전합니다. 빈칸은 영상 재생 시간과 같습니다.",
    "duration": "완성 영상의 재생 길이입니다. 초 단위이며, 빈칸은 6초입니다. "
                "유동 계산 시간과 다르게 지정하면 재생 속도가 달라집니다.",
    "fps": "영상의 초당 프레임 수입니다. 빈칸은 24 FPS입니다. 유동의 시간 스텝은 별도로 정합니다.",
    "video-width": "영상의 가로 픽셀 수입니다. 빈칸은 960 px입니다. MP4는 짝수가 필요합니다.",
    "video-height": "영상의 세로 픽셀 수입니다. 빈칸은 480 px입니다. MP4는 짝수가 필요합니다.",
    "field": "영상 색으로 보여줄 물리량입니다. speed는 속력, vorticity는 와도입니다. pressure는 사용자 형상 풍동에서 선택할 수 있습니다.",
    "overlay": "smoke는 상류에서 방출되어 속도장을 따라 움직이는 연속 연기 띠를 표시합니다. flow는 순간 유선과 후류 와류, none은 색상장만 표시합니다.",
    "format": "mp4는 FFmpeg로 동영상 한 개를 만들고, png는 프레임을 개별 이미지로 저장합니다.",
    "output": "결과가 들어갈 새 폴더입니다. 빈칸이면 다운로드에 실행 시각이 붙은 폴더를 만듭니다.",
    "dt": "한 번의 유동 계산이 진행할 수 있는 최대 물리 시간입니다. 빈칸은 0.03초입니다. 사용자 형상 풍동은 CFL 제한이 더 엄격하면 더 짧은 간격을 씁니다.",
    "cfl": "한 시간 스텝에서 셀 한 칸의 얼마까지 이동하도록 허용할지 정합니다. 단위는 없고, "
           "0보다 크고 0.5 이하여야 합니다. 빈칸은 0.5입니다.",
    "pressure-iterations": "한 시간 스텝에서 압력 방정식에 허용할 최대 반복 횟수입니다. 빈칸은 450회입니다.",
    "color-limit": "색상표 양 끝에 대응하는 값입니다. 속력은 0부터 이 값까지, 와도와 압력은 "
                   "−이 값부터 +이 값까지 표시합니다. 빈칸이면 유속과 선택한 물리량에 맞춰 자동으로 정합니다.",
    "panels": "에어포일 표면 패널 수입니다. 짝수이며 8개 이상이어야 합니다. 격자 셀 수와 영상 픽셀 수는 별개입니다. 빈칸은 80개입니다.",
    "sample-width": "에어포일 속도장을 평가할 가로 표본 수입니다. 영상 해상도와 독립적입니다. 빈칸은 240개입니다.",
    "height": "에어포일 외부 유동을 표시하는 세로 범위입니다. 단위는 m입니다. 빈칸은 영상 종횡비에 따라 정합니다. 경계 벽은 모델링하지 않습니다.",
    "scale": "염료 화면에서 계산 셀 하나를 몇 픽셀로 그릴지 정합니다. 빈칸은 6입니다.",
    "substeps": "염료 화면 프레임마다 진행할 계산 단계 수입니다. 빈칸은 1입니다.",
    "mouse-strength": "마우스로 유체를 저을 때 가하는 힘의 배율입니다. 빈칸은 7입니다.",
    "dye-rate": "마우스로 염료를 주입하는 속도입니다. 빈칸은 4입니다.",
    "exposure": "염료 화면의 색 밝기 배율입니다. 빈칸은 1.8입니다.",
    "screenshot": "염료 화면에서 S 키로 저장할 PNG 경로입니다. 빈칸은 artifacts/interactive-screenshot.png입니다.",
}
_DYE_FIELD_HELP = {
    "nx": "염료 계산의 가로 셀 수입니다. 빈칸은 96개입니다.",
    "ny": "염료 계산의 세로 셀 수입니다. 빈칸은 96개입니다.",
    "fps": "염료 창의 목표 화면 프레임 수입니다. 빈칸은 60 FPS입니다.",
    "pressure-iterations": "염료 계산의 압력 투영 반복 횟수입니다. 빈칸은 220회입니다.",
}


class _Tooltip:
    def __init__(self, widget: tk.Widget, text: str) -> None:
        self.widget = widget
        self.text = text
        self.timer: str | None = None
        self.popup: tk.Toplevel | None = None
        widget.bind("<Enter>", self.schedule, add="+")
        for event in ("<Leave>", "<ButtonPress>", "<Unmap>", "<Destroy>"):
            widget.bind(event, self.hide, add="+")

    def schedule(self, _event: tk.Event) -> None:
        self.hide()
        self.timer = self.widget.after(450, self.show)

    def show(self) -> None:
        self.timer = None
        if not self.widget.winfo_ismapped():
            return
        popup = self.popup = tk.Toplevel(self.widget)
        popup.withdraw()
        popup.overrideredirect(True)
        popup.attributes("-topmost", True)
        ttk.Label(popup, text=self.text, padding=(9, 7), wraplength=320, relief="solid").pack()
        popup.update_idletasks()
        x = min(self.widget.winfo_rootx(), self.widget.winfo_screenwidth() - popup.winfo_reqwidth())
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        if y + popup.winfo_reqheight() > self.widget.winfo_screenheight():
            y = self.widget.winfo_rooty() - popup.winfo_reqheight() - 6
        popup.geometry(f"+{max(0, x)}+{max(0, y)}")
        popup.deiconify()

    def hide(self, _event: tk.Event | None = None) -> None:
        if self.timer is not None:
            self.widget.after_cancel(self.timer)
            self.timer = None
        if self.popup is not None:
            if self.popup.winfo_exists():
                self.popup.destroy()
            self.popup = None


def render_arguments(mode: str, values: dict[str, str]) -> list[str]:
    """Build argv without a shell and leave empty fields to the CLI defaults."""
    if mode == "dye":
        return [mode, *(
            f"--{name}={values['dye-' + name].strip()}"
            for name in _DYE if values.get("dye-" + name, "").strip()
        )]
    if mode == "airfoil" and not all(values.get(key, "").strip() for key in ("naca", "chord")):
        raise ValueError("NACA 번호와 코드 길이를 입력하세요.")
    names = (*_COMMON, *_MODE_OPTIONS[mode], *(_PANEL if mode == "airfoil" else _GRID))
    return [mode, *(
        f"--{name}={values[name].strip()}"
        for name in names
        if values.get(name, "").strip()
    )]


class TunnelWindow:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("MAC Fluid")
        root.minsize(730, 660)
        root.geometry("810x740")
        root.protocol("WM_DELETE_WINDOW", self.close)

        self.values: dict[str, tk.StringVar] = {}
        self.mode = tk.StringVar(value="airfoil")
        self.mode_label = tk.StringVar(value="에어포일 풍동")
        self.status = tk.StringVar(value="모드와 조건을 선택하세요.")
        self.elapsed = tk.StringVar(value="")
        self.percent = tk.DoubleVar(value=0)
        self.result = tk.StringVar(value="")
        self.events: queue.SimpleQueue[tuple[str, str | int]] = queue.SimpleQueue()
        self.process: subprocess.Popen[str] | None = None
        self.started_at: float | None = None
        self.output: Path | None = None
        self.cancel_requested = False
        self.closing = False

        content = ttk.Frame(root, padding=16)
        content.pack(fill="both", expand=True)
        content.columnconfigure((0, 1), weight=1, uniform="settings")
        content.rowconfigure(8, weight=1)

        ttk.Label(content, text="MAC Fluid", font=("TkDefaultFont", 18, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 10)
        )
        selector = ttk.Combobox(
            content, textvariable=self.mode_label, state="readonly",
            values=tuple(_LABELS.values()), width=16,
        )
        selector.grid(row=0, column=1, sticky="e", pady=(0, 10))
        self.selector = selector
        selector.bind("<<ComboboxSelected>>", self.switch_mode)
        _Tooltip(selector, "염료를 실시간으로 보거나 에어포일·사용자 형상 풍동 영상을 렌더링합니다.")

        self.dye = self.section(content, "염료 시뮬레이션", 1, 0)
        for row, label, name, default in (
            (0, "가로 격자 Nx", "nx", "96"), (1, "세로 격자 Ny", "ny", "96"),
            (2, "셀 표시 배율", "scale", "6"), (3, "화면 FPS", "fps", "60"),
            (4, "프레임당 계산 단계", "substeps", "1"),
            (5, "압력 반복 상한", "pressure-iterations", "220"),
            (6, "마우스 힘", "mouse-strength", "7"),
            (7, "염료 주입량", "dye-rate", "4"),
            (8, "노출", "exposure", "1.8"),
            (9, "스크린샷 경로", "screenshot", ""),
        ):
            self.entry(self.dye, row, label, "dye-" + name, default)
        self.dye.grid_remove()

        self.airfoil = self.section(content, "에어포일 형상", 1, 0)
        self.entry(self.airfoil, 0, "NACA 번호", "naca", "2412")
        self.entry(self.airfoil, 1, "코드 길이 (m)", "chord", "0.30")
        self.entry(self.airfoil, 2, "시작 받음각 (°)", "aoa-start", "-20")
        self.entry(self.airfoil, 3, "종료 받음각 (°)", "aoa-end", "20")
        self.body = self.section(content, "시험체", 1, 0)
        self.entry(self.body, 0, "시험체 CSV", "body")
        ttk.Button(self.body, text="파일 선택", command=self.select_body).grid(row=1, column=1, sticky="e")
        ttk.Label(self.body, text="비워 두면 빈 풍동을 계산합니다.").grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(5, 0)
        )
        self.body.grid_remove()

        tunnel = self.section(content, "유동 범위", 1, 1)
        self.tunnel = tunnel
        self.entry(tunnel, 0, "유속 (m/s)", "speed", "1")
        self.entry(tunnel, 1, "풍동 길이 (m)", "length")
        self.panel_geometry = self.section(content, "표면·후류 계산", 2, 1)
        self.entry(self.panel_geometry, 0, "표면 패널 수", "panels", "80")
        self.entry(self.panel_geometry, 1, "가로 표본 수", "sample-width", "240")
        self.entry(self.panel_geometry, 2, "표시 높이 (m)", "height")
        self.choice(self.panel_geometry, 3, "흐름 표시", "overlay", ("smoke", "flow", "none"))
        self.grid_geometry = self.section(content, "풍동 격자", 2, 1)
        self.entry(self.grid_geometry, 0, "가로 격자 Nx", "nx")
        self.entry(self.grid_geometry, 1, "세로 격자 Ny", "ny")
        self.grid_geometry.grid_remove()

        timing = self.section(content, "시간 설정", 3, 0)
        self.timing = timing
        self.entry(timing, 0, "준비 시간 (s)", "warmup", "0.25")
        self.entry(timing, 1, "유동 계산 시간 (s)", "simulation-time")
        self.entry(timing, 2, "영상 재생 시간 (s)", "duration", "6")
        self.entry(timing, 3, "영상 FPS", "fps", "24")

        video = self.section(content, "렌더링 설정", 3, 1)
        self.video = video
        self.entry(video, 0, "영상 너비 (px)", "video-width", "960")
        self.entry(video, 1, "영상 높이 (px)", "video-height", "480")
        self.field_widget = self.choice(video, 2, "표시 물리량", "field", ("speed", "vorticity"))
        self.choice(video, 3, "저장 형식", "format", ("mp4", "png"))

        advanced_toggle = ttk.Checkbutton(content, text="고급 수치 설정", command=self.toggle_advanced)
        advanced_toggle.grid(row=4, column=0, sticky="w", pady=(6, 2))
        self.advanced_toggle = advanced_toggle
        _Tooltip(advanced_toggle, "시간 스텝, CFL, 압력 반복 횟수, 색상 범위 입력칸을 펼칩니다.")
        self.advanced = self.section(content, "고급 수치 설정", 5, 0)
        self.entry(self.advanced, 0, "시간 스텝 상한 (s)", "dt")
        self.entry(self.advanced, 1, "색상 범위 상한", "color-limit")
        self.grid_advanced = self.section(content, "격자 수치 설정", 6, 0)
        self.entry(self.grid_advanced, 0, "CFL 상한", "cfl")
        self.entry(self.grid_advanced, 1, "압력 반복 상한", "pressure-iterations")
        self.advanced.grid_remove()
        self.grid_advanced.grid_remove()

        output = self.section(content, "저장 위치", 5, 1)
        self.output_section = output
        self.entry(output, 0, "새 결과 폴더", "output")
        ttk.Button(output, text="상위 폴더 선택", command=self.select_output).grid(
            row=1, column=1, sticky="e"
        )
        ttk.Label(output, text="비워 두면 다운로드 폴더에 자동 저장합니다.").grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(5, 0)
        )

        controls = ttk.Frame(content)
        controls.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(12, 4))
        self.render_button = ttk.Button(controls, text="렌더링", command=self.start)
        self.render_button.pack(side="left")
        self.cancel_button = ttk.Button(controls, text="취소", command=self.cancel, state="disabled")
        self.cancel_button.pack(side="left", padx=6)
        self.open_button = ttk.Button(controls, text="결과 폴더 열기", command=self.open_result, state="disabled")
        self.open_button.pack(side="right")

        feedback = ttk.Frame(content)
        feedback.grid(row=8, column=0, columnspan=2, sticky="nsew")
        self.progressbar = ttk.Progressbar(feedback, variable=self.percent, maximum=100)
        self.progressbar.pack(fill="x", pady=(2, 6))
        status_row = ttk.Frame(feedback)
        self.status_row = status_row
        status_row.pack(fill="x")
        ttk.Label(status_row, textvariable=self.status).pack(side="left")
        ttk.Label(status_row, textvariable=self.elapsed).pack(side="right")
        self.result_entry = ttk.Entry(feedback, textvariable=self.result, state="readonly")
        self.result_entry.pack(fill="x", pady=(5, 4))
        self.log = tk.Text(feedback, height=4, wrap="word", state="disabled", relief="flat")
        self.log.pack(fill="both", expand=True)
        root.after(100, self.poll)

    def section(self, parent: ttk.Frame, title: str, row: int, column: int) -> ttk.LabelFrame:
        frame = ttk.LabelFrame(parent, text=title, padding=(10, 5))
        frame.grid(row=row, column=column, sticky="nsew", padx=4, pady=3)
        frame.columnconfigure(1, weight=1)
        return frame

    def entry(self, parent: ttk.LabelFrame, row: int, label: str, name: str, value: str = "") -> None:
        self.values[name] = tk.StringVar(value=value)
        widget = ttk.Entry(parent, textvariable=self.values[name], width=15)
        self.place_field(parent, row, label, name, widget)

    def choice(self, parent: ttk.LabelFrame, row: int, label: str, name: str, items: tuple[str, ...]) -> ttk.Combobox:
        self.values[name] = tk.StringVar(value=items[0])
        widget = ttk.Combobox(parent, textvariable=self.values[name], values=items, state="readonly")
        self.place_field(parent, row, label, name, widget)
        return widget

    def place_field(self, parent: ttk.LabelFrame, row: int, label: str, name: str, widget: tk.Widget) -> None:
        caption = ttk.Label(parent, text=label)
        caption.grid(row=row, column=0, sticky="w", padx=(0, 8), pady=2)
        widget.grid(row=row, column=1, sticky="ew", pady=2)
        base_name = name.removeprefix("dye-")
        help_text = _DYE_FIELD_HELP.get(base_name, _FIELD_HELP[base_name]) if name.startswith("dye-") else _FIELD_HELP[name]
        _Tooltip(caption, help_text)
        _Tooltip(widget, help_text)

    def switch_mode(self, _event: tk.Event) -> None:
        mode = next(key for key, value in _LABELS.items() if value == self.mode_label.get())
        self.mode.set(mode)
        for frame in (self.dye, self.airfoil, self.body, self.tunnel, self.panel_geometry,
                      self.grid_geometry, self.timing, self.video, self.output_section,
                      self.advanced, self.grid_advanced):
            frame.grid_remove()
        shown = {
            "dye": (self.dye,),
            "airfoil": (self.airfoil, self.tunnel, self.panel_geometry, self.timing, self.video, self.output_section),
            "wind-tunnel": (self.body, self.tunnel, self.grid_geometry, self.timing, self.video, self.output_section),
        }
        for frame in shown[mode]:
            frame.grid()
        self.advanced_toggle.grid() if mode != "dye" else self.advanced_toggle.grid_remove()
        if mode == "dye":
            self.progressbar.pack_forget()
            self.result_entry.pack_forget()
        else:
            self.progressbar.pack(fill="x", pady=(2, 6), before=self.status_row)
            self.result_entry.pack(fill="x", pady=(5, 4), before=self.log)
        self.field_widget.configure(values=("speed", "vorticity") if mode == "airfoil" else ("speed", "vorticity", "pressure"))
        if mode == "airfoil" and self.values["field"].get() == "pressure":
            self.values["field"].set("speed")
        self.render_button.configure(text="염료 창 열기" if mode == "dye" else "렌더링")
        self.cancel_button.configure(text="창 닫기" if mode == "dye" else "취소")

    def toggle_advanced(self) -> None:
        if self.advanced.winfo_ismapped():
            self.advanced.grid_remove()
            self.grid_advanced.grid_remove()
        else:
            self.advanced.grid()
            if self.mode.get() == "wind-tunnel":
                self.grid_advanced.grid()

    def select_body(self) -> None:
        file = filedialog.askopenfilename(parent=self.root, filetypes=(("CSV 외곽선", "*.csv"), ("모든 파일", "*")))
        if file:
            self.values["body"].set(file)

    def select_output(self) -> None:
        directory = filedialog.askdirectory(parent=self.root)
        if directory:
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            self.values["output"].set(str(Path(directory) / f"macfluid-{self.mode.get()}-{timestamp}"))

    def append_log(self, line: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", line + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def start(self) -> None:
        if self.process is not None:
            return
        try:
            values = {name: value.get() for name, value in self.values.items()}
            arguments = render_arguments(self.mode.get(), values)
            self.process = subprocess.Popen(
                [sys.executable, "-m", "macfluid", *arguments],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
            )
        except (OSError, ValueError) as error:
            messagebox.showerror("렌더링을 시작할 수 없습니다", str(error), parent=self.root)
            return

        self.cancel_requested = False
        self.running_mode = self.mode.get()
        self.output = None
        self.percent.set(0)
        self.result.set("")
        self.started_at = monotonic()
        self.elapsed.set("경과 00:00:00")
        self.status.set("염료 창을 열었습니다." if self.mode.get() == "dye" else "렌더링을 시작합니다.")
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.render_button.configure(state="disabled")
        self.selector.configure(state="disabled")
        self.open_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        threading.Thread(target=self.read_process, args=(self.process,), daemon=True).start()

    def read_process(self, process: subprocess.Popen[str]) -> None:
        assert process.stdout is not None
        with process.stdout:
            for line in process.stdout:
                self.events.put(("line", line.rstrip()))
        self.events.put(("exit", process.wait()))

    def poll(self) -> None:
        if self.started_at is not None:
            hours, remainder = divmod(int(monotonic() - self.started_at), 3600)
            minutes, seconds = divmod(remainder, 60)
            self.elapsed.set(f"경과 {hours:02d}:{minutes:02d}:{seconds:02d}")
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "exit":
                    self.finish(int(value))
                    if self.closing:
                        return
                else:
                    self.show_line(str(value))
        except queue.Empty:
            self.root.after(100, self.poll)

    def show_line(self, line: str) -> None:
        match = _PROGRESS.match(line)
        if match:
            self.percent.set(float(match[1]))
            if not self.cancel_requested:
                self.status.set(f"{match[1]}%  {match[2]}")
        else:
            if line.startswith("Output directory: "):
                self.output = Path(line.removeprefix("Output directory: "))
                self.result.set(str(self.output))
            self.append_log(line)

    def finish(self, code: int) -> None:
        self.process = None
        self.started_at = None
        self.render_button.configure(state="normal")
        self.selector.configure(state="readonly")
        self.cancel_button.configure(state="disabled")
        if self.running_mode == "dye" and code == 0:
            self.status.set("염료 창을 닫았습니다.")
        elif code == 0 and self.output is not None and self.output.is_dir():
            self.percent.set(100)
            self.status.set("100%  저장 완료")
            self.open_button.configure(state="normal")
        elif self.cancel_requested:
            self.status.set("렌더링을 취소했습니다.")
        else:
            self.status.set("렌더링에 실패했습니다. 아래 로그를 확인하세요.")
        if self.closing:
            self.root.destroy()

    def cancel(self) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        try:
            if self.running_mode == "dye":
                self.process.terminate()
            else:
                self.process.send_signal(signal.SIGINT)
        except ProcessLookupError:
            return
        self.cancel_requested = True
        self.cancel_button.configure(state="disabled")
        self.status.set("렌더링을 중단하는 중입니다.")

    def close(self) -> None:
        if self.process is None:
            self.root.destroy()
        elif messagebox.askyesno("풍동 닫기", "현재 렌더링을 취소하고 창을 닫을까요?", parent=self.root):
            self.closing = True
            self.cancel()

    def open_result(self) -> None:
        if self.output is None:
            return
        try:
            subprocess.Popen(["open", str(self.output)])
        except OSError as error:
            messagebox.showerror("폴더를 열 수 없습니다", str(error), parent=self.root)


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__, prog="macfluid gui").parse_args(argv)
    root = tk.Tk()
    TunnelWindow(root)
    root.mainloop()
    return 0
