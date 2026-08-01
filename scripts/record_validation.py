from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from macfluid.config import SimConfig
from macfluid.interaction import MouseInput
from macfluid.operators import cell_centered_velocity
from macfluid.render import render_dye, write_png
from macfluid.simulation import step
from macfluid.state import make_state


def _normalize_signed(field: np.ndarray, scale: float) -> np.ndarray:
    normalized = np.clip(field / max(scale, 1e-12), -1.0, 1.0)
    image = np.zeros((*field.shape, 3), dtype=np.float64)
    image[..., 0] = np.maximum(normalized, 0.0)
    image[..., 2] = np.maximum(-normalized, 0.0)
    image[..., 1] = 1.0 - np.abs(normalized)
    return (np.flipud(image) * 255.0 + 0.5).astype(np.uint8)


def _normalize_positive(field: np.ndarray, percentile: float = 98.0) -> np.ndarray:
    scale = float(np.percentile(field, percentile))
    normalized = np.clip(field / max(scale, 1e-12), 0.0, 1.0)
    image = np.zeros((*field.shape, 3), dtype=np.float64)
    image[..., 0] = normalized
    image[..., 1] = np.sqrt(normalized)
    image[..., 2] = 1.0 - normalized
    return (np.flipud(image) * 255.0 + 0.5).astype(np.uint8)


def _upscale(image: np.ndarray, factor: int) -> np.ndarray:
    return np.repeat(np.repeat(image, factor, axis=0), factor, axis=1)


def _compose_frame(state, config: SimConfig, scale: int) -> np.ndarray:
    dye = _upscale(render_dye(state.dye, exposure=2.0), scale)
    max_div = float(np.max(np.abs(state.divergence)))
    divergence = _upscale(_normalize_signed(state.divergence, max_div), scale)
    uc, vc = cell_centered_velocity(state.u, state.v)
    speed = _upscale(_normalize_positive(np.sqrt(uc * uc + vc * vc)), scale)
    gutter = np.full((config.ny * scale, 8, 3), 18, dtype=np.uint8)
    return np.concatenate([dye, gutter, divergence, gutter, speed], axis=1)


def _mouse_for_frame(t: float) -> MouseInput:
    angle = 2.0 * math.pi * t
    x = 0.5 + 0.22 * math.cos(angle)
    y = 0.5 + 0.18 * math.sin(1.5 * angle)
    vx = -0.22 * 2.0 * math.pi * math.sin(angle)
    vy = 0.18 * 1.5 * 2.0 * math.pi * math.cos(1.5 * angle)
    color = np.array(
        [
            0.15 + 0.75 * (0.5 + 0.5 * math.sin(angle)),
            0.25 + 0.65 * (0.5 + 0.5 * math.sin(angle + 2.1)),
            0.35 + 0.55 * (0.5 + 0.5 * math.sin(angle + 4.2)),
        ],
        dtype=np.float64,
    )
    return MouseInput(
        pressed=True,
        position=np.array([x, y], dtype=np.float64),
        velocity=np.array([vx, vy], dtype=np.float64),
        color=color,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-dir", type=Path, default=Path("artifacts/validation_frames"))
    parser.add_argument("--telemetry", type=Path, default=Path("artifacts/validation-telemetry.csv"))
    parser.add_argument("--frames", type=int, default=180)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--nx", type=int, default=96)
    parser.add_argument("--ny", type=int, default=96)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--pressure-iterations", type=int, default=400)
    parser.add_argument("--mouse-strength", type=float, default=3.0)
    args = parser.parse_args()

    config = SimConfig(
        nx=args.nx,
        ny=args.ny,
        pressure_iterations=args.pressure_iterations,
        mouse_strength=args.mouse_strength,
    )
    state = make_state(config)
    args.frames_dir.mkdir(parents=True, exist_ok=True)
    args.telemetry.parent.mkdir(parents=True, exist_ok=True)

    with args.telemetry.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "frame",
                "projection_before",
                "projection_after",
                "max_dye",
                "max_speed",
            ],
        )
        writer.writeheader()
        for frame in range(args.frames):
            t = frame / max(args.frames - 1, 1)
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
