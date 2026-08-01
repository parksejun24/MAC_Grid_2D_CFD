from __future__ import annotations

import argparse
import struct
import zlib
from pathlib import Path

import numpy as np

from .config import SimConfig
from .grid import screen_to_world
from .interaction import MouseInput
from .simulation import step
from .state import make_state


def render_dye(dye: np.ndarray, exposure: float = 1.5) -> np.ndarray:
    image = 1.0 - np.exp(-exposure * np.maximum(dye, 0.0))
    image = np.clip(image, 0.0, 1.0)
    # Convert world y-up row order to conventional image top-row first.
    image = np.flipud(image)
    return (image * 255.0 + 0.5).astype(np.uint8)


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    body = kind + payload
    return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def write_png(path: str | Path, image: np.ndarray) -> None:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be uint8 RGB")
    height, width, _ = image.shape
    rows = b"".join(b"\x00" + image[j].tobytes() for j in range(height))
    payload = b"\x89PNG\r\n\x1a\n"
    payload += _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    payload += _png_chunk(b"IDAT", zlib.compress(rows, level=6))
    payload += _png_chunk(b"IEND", b"")
    Path(path).write_bytes(payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("smoke.png"))
    parser.add_argument("--nx", type=int, default=64)
    parser.add_argument("--ny", type=int, default=64)
    args = parser.parse_args(argv)

    config = SimConfig(nx=args.nx, ny=args.ny, pressure_iterations=100)
    state = make_state(config)
    pos = np.array(screen_to_world(config, args.nx // 2, args.ny // 2, args.nx, args.ny))
    mouse = MouseInput(
        pressed=True,
        position=pos,
        velocity=np.array([0.35, 0.1]),
        color=np.array([0.1, 0.7, 1.0]),
    )
    for _ in range(max(args.steps, 0)):
        step(state, config, config.dt, mouse)
    write_png(args.out, render_dye(state.dye))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
