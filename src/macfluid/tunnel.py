"""Configure an offline wind tunnel run and publish its rendered results."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import tempfile
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

import numpy as np

from .config import SimConfig
from .operators import compute_divergence
from .render import write_png
from .smoke import SmokeTracers
from .tunnel_render import flow_image, mp4_writer, panel_flow_image, video_encoder

if TYPE_CHECKING:
    from .tunnel_solver import TunnelSolver


class _RenderProgress:
    """Refresh a terminal line or write periodic checkpoints to redirected logs."""

    def __init__(self) -> None:
        self.stream = sys.stderr
        self.terminal = self.stream.isatty()
        self.width = 28
        self.previous_length = 0
        self.last_update = -math.inf
        self.last_percent = -1.0

    def __enter__(self) -> _RenderProgress:
        return self

    def __exit__(self, *_error: object) -> None:
        if self.terminal and self.previous_length:
            print(file=self.stream, flush=True)

    def update(
        self, fraction: float, stage: str, *, force: bool = False, finished: bool = False
    ) -> None:
        percent = 100.0 if finished else min(99.0, 100 * fraction)
        now = monotonic()
        elapsed = now - self.last_update
        if not force and not finished:
            if self.terminal and elapsed < 0.25:
                return
            if not self.terminal and percent // 5 <= self.last_percent // 5 and elapsed < 2:
                return

        filled = int(percent * self.width / 100)
        bar = "#" * filled + "-" * (self.width - filled)
        label = f"{percent:.3f}" if 0 < percent < 1 else str(int(percent))
        line = f"[{bar}] {label:>3}%  {stage}"
        if self.terminal:
            print("\r" + line.ljust(self.previous_length), end="", file=self.stream, flush=True)
            self.previous_length = len(line)
        else:
            print(line, file=self.stream, flush=True)
        self.last_update = now
        self.last_percent = percent


def add_arguments(parser: argparse.ArgumentParser, airfoil: bool) -> None:
    parser.add_argument("--speed", type=float, default=1.0, help="inlet speed in m/s")
    parser.add_argument("--nx", type=int, help="horizontal MAC cells")
    parser.add_argument("--ny", type=int, help="vertical MAC cells")
    parser.add_argument("--length", type=float, help="tunnel length in m (default: 10 m or 10 chords)")
    parser.add_argument("--dt", type=float, default=0.03, help="maximum solver step in seconds")
    parser.add_argument("--cfl", type=float, help="maximum grid-cell travel per MAC step")
    parser.add_argument("--pressure-iterations", type=int)
    parser.add_argument("--warmup", type=float, default=0.25, help="unrecorded settling time in seconds")
    parser.add_argument("--simulation-time", type=float, help="recorded physical time in seconds")
    parser.add_argument("--duration", type=float, default=6.0, help="playback duration in seconds")
    parser.add_argument("--fps", type=int, default=24, help="output frames per second")
    parser.add_argument("--video-width", type=int, default=960)
    parser.add_argument("--video-height", type=int, default=480)
    parser.add_argument("--field", choices=("speed", "vorticity", "pressure"), default="speed")
    parser.add_argument("--color-limit", type=float, help="fixed color scale limit in field units")
    parser.add_argument("--format", choices=("mp4", "png"), default="mp4")
    parser.add_argument("--output", type=Path, help="result directory (default: a new folder in ~/Downloads)")
    if airfoil:
        parser.add_argument("--solver", choices=("panel", "mac"), default="panel")
        parser.add_argument("--panels", type=int, help="even surface panel count (default: 80)")
        parser.add_argument("--height", type=float, help="panel viewing height in m")
        parser.add_argument("--sample-width", type=int, help="panel field samples across the view (default: 240)")
        parser.add_argument(
            "--overlay", choices=("smoke", "flow", "none"),
            help="passive smoke traces (default), instantaneous streamlines or field only",
        )
        parser.add_argument("--naca", required=True, help="NACA designation, for example 2412")
        parser.add_argument("--chord", type=float, required=True, help="physical chord length in m")
        parser.add_argument("--aoa-start", type=float, default=-5.0, help="initial nose-up AoA in degrees")
        parser.add_argument("--aoa-end", type=float, default=15.0, help="final nose-up AoA in degrees")
    else:
        parser.add_argument("--body", type=Path, help="closed outline as x,y CSV in world meters")


def load_body(path: Path) -> np.ndarray:
    """Load an ordered polygon with an x,y header and optional repeated closing point."""
    with path.open(newline="", encoding="utf-8-sig") as source:
        rows = csv.reader(source, skipinitialspace=True)
        if [name.strip().lower() for name in next(rows, [])] != ["x", "y"]:
            raise ValueError("body CSV must start with an x,y header")
        try:
            polygon = np.array([[float(x), float(y)] for x, y in (row for row in rows if row)], dtype=float)
        except ValueError as error:
            raise ValueError("body CSV requires two finite numeric coordinates per row") from error

    if len(polygon) > 0 and np.array_equal(polygon[0], polygon[-1]):
        polygon = polygon[:-1]
    if polygon.shape != (len(polygon), 2) or len(polygon) < 3 or not np.all(np.isfinite(polygon)):
        raise ValueError("body CSV requires at least three finite, ordered outline vertices")
    if len(np.unique(polygon, axis=0)) != len(polygon):
        raise ValueError("body CSV contains repeated vertices")
    other = np.roll(polygon, -1, axis=0)
    area = np.sum(polygon[:, 0] * other[:, 1] - other[:, 0] * polygon[:, 1])
    if area == 0.0:
        raise ValueError("body CSV outline must enclose a nonzero area")
    return polygon


def pitch(time: float, duration: float, initial: float, final: float) -> tuple[float, float]:
    """Return nose-up degrees and degrees/s for a smooth start and stop."""
    fraction = min(1.0, max(0.0, time / duration))
    change = final - initial
    return (
        initial + change * fraction**2 * (3.0 - 2.0 * fraction),
        change * 6.0 * fraction * (1.0 - fraction) / duration,
    )


def _validate_options(args: argparse.Namespace, physical_time: float) -> None:
    for name, value in (
        ("speed", args.speed), ("dt", args.dt), ("duration", args.duration),
        ("simulation-time", physical_time),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"--{name} must be positive and finite")
    if not math.isfinite(args.warmup) or args.warmup < 0.0:
        raise ValueError("--warmup must be finite and nonnegative")
    if min(args.fps, args.video_width, args.video_height) <= 0:
        raise ValueError("fps and video dimensions must be positive")
    if args.format == "mp4" and (args.video_width % 2 or args.video_height % 2):
        raise ValueError("MP4 width and height must be even")
    if args.color_limit is not None and (not math.isfinite(args.color_limit) or args.color_limit <= 0.0):
        raise ValueError("--color-limit must be positive and finite")


def _build_geometry(
    args: argparse.Namespace,
) -> tuple[SimConfig, np.ndarray | None, tuple[float, float] | None]:
    airfoil = args.mode == "airfoil"
    length = args.length if args.length is not None else (10.0 * args.chord if airfoil else 10.0)
    if not math.isfinite(length) or length <= 0.0 or min(args.nx, args.ny) < 4:
        raise ValueError("tunnel length must be positive and finite, with at least four cells per axis")
    config = SimConfig(
        nx=args.nx, ny=args.ny, width=length, height=(length / args.nx) * args.ny,
        dt=args.dt, pressure_iterations=args.pressure_iterations,
    )
    if not airfoil:
        return config, None if args.body is None else load_body(args.body), None

    from .airfoils import naca_polygon

    if not all(math.isfinite(angle) for angle in (args.aoa_start, args.aoa_end)):
        raise ValueError("AoA bounds must be finite")
    polygon = naca_polygon(args.naca, args.chord)
    pivot = (0.35 * config.width, 0.5 * config.height)
    polygon += (pivot[0] - 0.25 * args.chord, pivot[1])
    return config, polygon, pivot


def _color_limit(args: argparse.Namespace, config: SimConfig) -> float:
    if args.color_limit is not None:
        return args.color_limit
    if args.field == "vorticity":
        return 4.0 * args.speed / (args.chord if args.mode == "airfoil" else config.height)
    if args.field == "pressure":
        return 0.5 * config.rho * args.speed**2
    return 1.6 * args.speed


def _initial_measurement(solver: TunnelSolver) -> dict[str, float]:
    state = solver.state
    config = solver.config
    divergence = compute_divergence(state.u, state.v, config)
    divergence[solver.solid] = 0.0
    residual = float(np.max(np.abs(divergence)))
    return {
        "projection_before": residual,
        "projection_after": residual,
        "inlet_flux": float(np.sum(state.u[:, 0]) * config.dy),
        "outlet_flux": float(np.sum(state.u[:, -1]) * config.dy),
    }


def _output_path(args: argparse.Namespace) -> Path:
    if args.output is not None:
        return args.output.expanduser().absolute()
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    return Path.home() / "Downloads" / f"macfluid-{args.mode}-{timestamp}"


def _panel_geometry(
    args: argparse.Namespace,
) -> tuple[float, float, np.ndarray, tuple[float, float]]:
    from .airfoils import naca_polygon

    width = 10 * args.chord if args.length is None else args.length
    height = width * args.video_height / args.video_width if args.height is None else args.height
    if not all(math.isfinite(value) and value > 0 for value in (width, height)):
        raise ValueError("panel viewing length and height must be positive and finite")
    if not all(math.isfinite(angle) for angle in (args.aoa_start, args.aoa_end)):
        raise ValueError("AoA bounds must be finite")
    pivot = (0.35 * width, 0.5 * height)
    polygon = naca_polygon(args.naca, args.chord, points=max(160, 1 + args.panels // 2))
    polygon += (pivot[0] - 0.25 * args.chord, pivot[1])
    return width, height, polygon, pivot


def run(args: argparse.Namespace) -> Path:
    """Simulate, render to a temporary directory, then publish a complete run."""
    physical_time = args.duration if args.simulation_time is None else args.simulation_time
    _validate_options(args, physical_time)
    initial = getattr(args, "aoa_start", 0.0)
    final = getattr(args, "aoa_end", 0.0)
    is_panel = getattr(args, "solver", "mac") == "panel"
    panel: VortexPanelSolver | None = None
    mac: TunnelSolver | None = None
    smoke: SmokeTracers | None = None
    polygon: np.ndarray | None
    pivot: tuple[float, float] | None
    if is_panel:
        from .vortex_panel import VortexPanelSolver

        if args.field == "pressure" or any(
            value is not None for value in (args.nx, args.ny, args.cfl, args.pressure_iterations)
        ):
            raise ValueError("grid, CFL, pressure iterations and pressure field require --solver mac")
        args.panels = 80 if args.panels is None else args.panels
        args.sample_width = 240 if args.sample_width is None else args.sample_width
        args.overlay = args.overlay or "smoke"
        if args.panels < 8 or args.panels % 2:
            raise ValueError("--panels must be an even integer of at least 8")
        if args.sample_width < 2:
            raise ValueError("--sample-width must be at least 2")
        width_m, height_m, panel_polygon, panel_pivot = _panel_geometry(args)
        polygon, pivot = panel_polygon, panel_pivot
        panel = VortexPanelSolver(panel_polygon, panel_pivot, args.chord, args.speed, panels=args.panels)
        limit = args.color_limit or (
            4 * args.speed / args.chord if args.field == "vorticity" else 1.6 * args.speed
        )
        dt_limit = min(args.dt, 0.25 * args.chord / args.speed)
        measurement = panel.step(0.0, angle=initial, angular_velocity=0.0)
        if args.overlay == "smoke":
            smoke = SmokeTracers(width_m, height_m, args.chord, args.speed)
        backend_label = f"{args.panels} surface panels + discrete wake"
    else:
        from .tunnel_solver import TunnelSolver

        if any(getattr(args, name, None) is not None for name in ("panels", "height", "sample_width", "overlay")):
            raise ValueError("surface panels, viewing height, sample width and overlay require the panel solver")
        args.nx = (240 if args.mode == "airfoil" else 160) if args.nx is None else args.nx
        args.ny = (120 if args.mode == "airfoil" else 80) if args.ny is None else args.ny
        args.cfl = 0.5 if args.cfl is None else args.cfl
        args.pressure_iterations = 450 if args.pressure_iterations is None else args.pressure_iterations
        if not 0.0 < args.cfl <= 0.5 or args.pressure_iterations <= 0:
            raise ValueError("--cfl must be in (0, 0.5] and --pressure-iterations must be positive")
        config, polygon, pivot = _build_geometry(args)
        width_m, height_m = config.width, config.height
        limit = _color_limit(args, config)
        mac = TunnelSolver(config, args.speed, polygon, pivot)
        mac.set_pose(-initial)
        measurement = _initial_measurement(mac)
        dt_limit = min(args.dt, args.cfl * config.h / args.speed)
        backend_label = f"{config.nx} x {config.ny} MAC grid"
    frames = math.ceil(args.duration * args.fps)
    if frames < 2:
        raise ValueError("--duration and --fps must produce at least two frames")
    output = _output_path(args)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output already exists: {output}")
    ffmpeg = video_encoder() if args.format == "mp4" else None
    total_time = args.warmup + physical_time
    completed_steps = 0

    def advance(time: float, target: float, warmup: bool, stage: str) -> float:
        nonlocal measurement, completed_steps
        max_rate = 0.0 if warmup else 1.5 * abs(final - initial) / physical_time
        phase_duration = args.warmup if warmup else physical_time
        while target - time > 1e-12:
            safe_dt = mac.safe_dt(args.cfl, max_rate) if mac is not None else dt_limit
            if panel is not None and max_rate:
                safe_dt = min(safe_dt, 2.0 / max_rate)
            dt = min(args.dt, target - time, safe_dt)
            if not math.isfinite(dt) or dt <= 0.0 or time + dt == time:
                raise RuntimeError("wind tunnel cannot advance with the current time step")
            time += dt
            angle, rate = (initial, 0.0) if warmup else pitch(time, physical_time, initial, final)
            # The section runs left to right. Positive incidence raises its leading edge.
            if panel is not None:
                prediction = smoke.predict(dt, panel.velocity) if smoke is not None else None
                measurement = panel.step(dt, angle=angle, angular_velocity=rate)
                if smoke is not None and prediction is not None:
                    smoke.correct(prediction, panel.velocity, panel.polygon)
            else:
                assert mac is not None
                measurement = mac.step(dt, angle=-angle, angular_velocity=-rate)
            if not all(math.isfinite(value) for value in measurement.values()):
                raise RuntimeError("wind tunnel solution became non-finite")
            completed_steps += 1
            progress.update(
                (time if warmup else args.warmup + time) / total_time,
                f"{stage} · {time:.6f}/{phase_duration:g} s · step {completed_steps:,}",
            )
        return target

    output.parent.mkdir(parents=True, exist_ok=True)
    with _RenderProgress() as progress, tempfile.TemporaryDirectory(
        prefix=".wind-tunnel-", dir=output.parent
    ) as temporary:
        staged = Path(temporary) / "result"
        staged.mkdir()
        if ffmpeg is None:
            (staged / "frames").mkdir()
        settings = {
            **vars(args), "solver": "panel" if is_panel else "mac",
            "output": str(output), "width_m": width_m, "height_m": height_m,
            "recorded_time_s": physical_time, "playback_time_s": frames / args.fps,
            "frame_count": frames, "actual_color_limit": limit, "pivot_m": pivot,
        }
        (staged / "settings.json").write_text(
            json.dumps(settings, indent=2, default=str) + "\n", encoding="utf-8"
        )
        if polygon is not None:
            np.savetxt(staged / "body.csv", polygon, delimiter=",", header="x,y", comments="")
        print(f"Rendering {frames} frames using {backend_label}", file=sys.stderr, flush=True)
        print(f"Output directory: {output}", file=sys.stderr, flush=True)
        minimum_steps = math.ceil(total_time / dt_limit)
        print(f"At least {minimum_steps:,} solver steps at the time step limit", file=sys.stderr, flush=True)
        if args.warmup:
            progress.update(0.0, "Warming up", force=True)
            advance(0.0, args.warmup, warmup=True, stage="Warming up")
        progress.update(args.warmup / total_time, f"Starting {frames} frames", force=True)
        time = 0.0
        encoder = (
            mp4_writer(ffmpeg, staged / "flow.mp4", args.video_width, args.video_height, args.fps)
            if ffmpeg is not None else nullcontext()
        )
        with encoder as process, (staged / "telemetry.csv").open("w", newline="") as log:
            writer = csv.DictWriter(log, fieldnames=[
                "frame", "video_time_s", "simulation_time_s", "aoa_deg",
                *(["solid_cells"] if mac is not None else []),
                *measurement.keys(),
            ])
            writer.writeheader()
            for frame in range(frames):
                time = advance(
                    time, frame * physical_time / (frames - 1), warmup=False,
                    stage=f"Simulating frame {frame + 1}/{frames}",
                )
                angle, _ = pitch(time, physical_time, initial, final)
                if panel is not None:
                    image = panel_flow_image(
                        panel, width_m, height_m, args.field, limit,
                        args.video_width, args.video_height, args.sample_width,
                        overlay=args.overlay == "flow",
                        smoke=smoke.streak_segments(panel.polygon) if smoke is not None else None,
                    )
                else:
                    assert mac is not None
                    image = flow_image(
                        mac.state, mac.solid, mac.config, args.field, limit,
                        args.video_width, args.video_height,
                    )
                if process is not None:
                    assert process.stdin is not None
                    process.stdin.write(image.tobytes())
                else:
                    write_png(staged / "frames" / f"{frame:06d}.png", image)
                writer.writerow({
                    "frame": frame, "video_time_s": frame / args.fps,
                    "simulation_time_s": time, "aoa_deg": angle,
                    **({"solid_cells": int(np.count_nonzero(mac.solid))} if mac is not None else {}),
                    **measurement,
                })
                progress.update((args.warmup + time) / total_time, f"Rendered {frame + 1}/{frames} frames")
            progress.update(
                1.0, "Finalizing MP4" if ffmpeg else "Saving PNG results", force=True
            )
        write_png(staged / "final.png", image)
        if panel is not None:
            np.savetxt(
                staged / "wake.csv", np.column_stack((panel.wake_positions, panel.wake_strengths)),
                delimiter=",", header="x_m,y_m,circulation_m2_s", comments="",
            )
        staged.rename(output)
        progress.update(1.0, "Saved", finished=True)
    return output
