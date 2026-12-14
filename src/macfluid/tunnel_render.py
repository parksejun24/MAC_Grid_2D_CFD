"""Render and encode wind tunnel frames without a display server."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

import numpy as np

from .config import SimConfig
from .operators import cell_centered_velocity
from .sampling import bilinear_sample_grid_many
from .state import FluidState

if TYPE_CHECKING:
    from .vortex_panel import VortexPanelSolver


def _colorize(values: np.ndarray, field: str, color_limit: float) -> np.ndarray:
    colors: tuple[tuple[int, int, int], ...]
    levels: tuple[float, ...]
    if field == "speed":
        colors = ((11, 23, 44), (22, 102, 157), (38, 187, 174), (251, 211, 98))
        levels = (0.0, 0.27, 0.63, 1.0)
    else:
        colors = ((35, 100, 190), (232, 235, 235), (194, 48, 56))
        levels = (-1.0, 0.0, 1.0)

    scaled = values / color_limit
    return np.stack(
        [np.interp(scaled, levels, channel) for channel in zip(*colors)], axis=-1
    ).astype(np.uint8)


def flow_image(
    state: FluidState,
    solid: np.ndarray,
    config: SimConfig,
    field: str,
    color_limit: float,
    width: int,
    height: int,
) -> np.ndarray:
    """Colorize a physical field with a fixed scale and preserve domain aspect."""
    if field == "pressure":
        values = state.pressure
    else:
        uc, vc = cell_centered_velocity(state.u, state.v)
        if field == "vorticity":
            values = np.gradient(vc, config.dx, axis=1) - np.gradient(uc, config.dy, axis=0)
        else:
            values = np.hypot(uc, vc)

    image = _colorize(values, field, color_limit)
    image[solid] = (26, 29, 37)
    scale = min(width / config.nx, height / config.ny)
    image_width = max(1, round(config.nx * scale))
    image_height = max(1, round(config.ny * scale))
    x = np.arange(image_width) * config.nx // image_width
    y = np.arange(image_height) * config.ny // image_height
    x0, y0 = (width - image_width) // 2, (height - image_height) // 2
    canvas = np.full((height, width, 3), 12, dtype=np.uint8)
    canvas[y0:y0 + image_height, x0:x0 + image_width] = image[::-1][y[:, None], x]
    return canvas


def _draw_panel_flow(
    image: np.ndarray, inside: np.ndarray, velocity: np.ndarray,
    wake: np.ndarray, circulation: np.ndarray, *, light_background: bool,
) -> None:
    """Trace instantaneous streamlines and mark the signed discrete wake."""
    height, width = inside.shape
    ny, nx = velocity.shape[:2]
    ink = np.zeros_like(inside)
    step = max(2, min(8, round(width / 240)))
    arrow_interval = max(8, width // (6 * step))
    seeds = np.linspace(0.06 * height, 0.94 * height, 23)
    points = np.column_stack((np.full_like(seeds, 0.5), seeds))

    def pixels(points: np.ndarray) -> np.ndarray:
        return np.floor(points).astype(np.intp)

    def direction(points: np.ndarray) -> np.ndarray:
        uv = bilinear_sample_grid_many(
            velocity, points[:, 0] * nx / width - 0.5, points[:, 1] * ny / height - 0.5
        )
        return uv / np.maximum(np.linalg.norm(uv, axis=1, keepdims=True), 1e-12)

    def draw_segments(start: np.ndarray, end: np.ndarray, subdivisions: int) -> None:
        samples = start[:, None] + np.linspace(0, 1, subdivisions)[None, :, None] * (end - start)[:, None]
        px, py = pixels(samples.reshape(-1, 2)).T
        valid = (px >= 0) & (px < width) & (py >= 0) & (py < height)
        ink[py[valid], px[valid]] = True

    for index in range(2 * width // step + 2):
        if not len(points):
            break
        tangent = direction(points + 0.5 * step * direction(points))
        target = points + step * tangent
        draw_segments(points, target, 2 * step + 1)
        if index % arrow_interval == arrow_interval // 2:
            normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
            for side in (-1, 1):
                tail = target - 6 * tangent + side * 3 * normal
                draw_segments(tail, target, 10)
        px, py = pixels(target).T
        valid = (px >= 0) & (px < width) & (py >= 0) & (py < height)
        points = target[valid]
        points = points[~inside[py[valid], px[valid]]]

    ink &= ~inside
    line_color = (30, 45, 60) if light_background else (244, 251, 255)
    image[ink] = (image[ink].astype(np.uint16) + 2 * np.array(line_color)) // 3
    if len(circulation):
        px, py = pixels(wake * [width, height]).T
        visible = (px >= 0) & (px < width) & (py >= 0) & (py < height)
        scale = max(np.max(np.abs(circulation[visible]), initial=0.0), 1e-12)
        # Keep weak dots small and make rotation sign visible even over a speed map.
        for x, y, strength in zip(px[visible], py[visible], circulation[visible]):
            if abs(strength) < max(0.003 * scale, 1e-12):
                continue
            radius = max(1, round(min(width, height) * (0.003 + 0.005 * np.sqrt(abs(strength) / scale))))
            xs = slice(max(0, x - radius), x + radius + 1)
            ys = slice(max(0, y - radius), y + radius + 1)
            xx, yy = np.meshgrid(np.arange(xs.start, min(width, xs.stop)),
                                 np.arange(ys.start, min(height, ys.stop)))
            disk = (xx - x)**2 + (yy - y)**2 <= radius**2
            color = (251, 111, 46) if strength > 0 else (88, 70, 234)
            image[ys, xs][disk] = color


def _draw_smoke(image: np.ndarray, segments: np.ndarray, opacity: np.ndarray) -> None:
    """Rasterize continuous smoke ribbons with interpolated opacity and soft edges."""
    height, width = image.shape[:2]
    image[:] = (image.astype(np.uint16) * 3 // 8 + [7, 11, 17]).astype(np.uint8)
    if not len(segments):
        return

    start, end = np.moveaxis(segments, 1, 0)
    delta = end - start
    count = 2 + np.ceil(2 * np.max(np.abs(delta), axis=1)).astype(int)
    segment = np.repeat(np.arange(len(count)), count)
    offset = np.repeat(np.cumsum(count) - count, count)
    t = (np.arange(len(segment)) - offset) / (count[segment] - 1)
    points = start[segment] + delta[segment] * t[:, None] - 0.5
    strength = opacity[segment, 0] * (1 - t) + opacity[segment, 1] * t
    pixel = np.floor(points).astype(np.intp)
    x, y = pixel.T
    fx, fy = (points - pixel).T
    alpha = np.zeros((height, width), dtype=np.float32)
    for dx, dy, coverage in (
        (0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
        (0, 1, (1 - fx) * fy), (1, 1, fx * fy),
    ):
        ix, iy = x + dx, y + dy
        valid = (0 <= ix) & (ix < width) & (0 <= iy) & (iy < height)
        np.maximum.at(alpha, (iy[valid], ix[valid]), (strength * coverage)[valid])
    # A soft separable kernel blends at subpixel edges without repeating offset lines.
    radius = max(2, round(height / 270))
    offsets = np.arange(-radius, radius + 1)
    weights = np.exp(-0.5 * (offsets / (radius * 0.55))**2)
    weights /= weights.sum()
    padded_x = np.pad(alpha, ((0, 0), (radius, radius)))
    horizontal = sum(weight * padded_x[:, i:i + width] for i, weight in enumerate(weights))
    padded_y = np.pad(horizontal, ((radius, radius), (0, 0)))
    soft = sum(weight * padded_y[i:i + height] for i, weight in enumerate(weights))
    alpha = np.minimum(0.92, 0.30 * alpha + 1.60 * soft)
    lit = alpha > 0.0
    a = alpha[lit, None]
    image[lit] = np.rint(image[lit] * (1.0 - a) + [231, 247, 255] * a).astype(np.uint8)


def panel_flow_image(
    solver: VortexPanelSolver,
    width_m: float,
    height_m: float,
    field: str,
    color_limit: float,
    width: int,
    height: int,
    sample_width: int,
    overlay: bool = True,
    smoke: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Sample the instantaneous panel solution and rasterize its exact viewport."""
    pixels_per_m = min(width / width_m, height / height_m)
    image_width = max(1, round(width_m * pixels_per_m))
    image_height = max(1, round(height_m * pixels_per_m))
    sample_width = min(sample_width, image_width)
    sample_height = min(image_height, max(1, round(sample_width * height_m / width_m)))
    sx = (np.arange(sample_width) + 0.5) * width_m / sample_width
    sy = (np.arange(sample_height) + 0.5) * height_m / sample_height
    sample_points = np.column_stack([coordinate.ravel() for coordinate in np.meshgrid(sx, sy)])
    if field == "vorticity":
        values = solver.vorticity(sample_points)
        if overlay:
            # A smaller velocity sample suffices for the line overlay.
            stride = max(1, sample_width // 100)
            nx = max(1, sample_width // stride)
            ny = max(1, sample_height // stride)
            gx = (np.arange(nx) + 0.5) * width_m / nx
            gy = (np.arange(ny) + 0.5) * height_m / ny
            points = np.column_stack([coordinate.ravel() for coordinate in np.meshgrid(gx, gy)])
            vector_grid = solver.velocity(points).reshape(ny, nx, 2)
    else:
        velocity = solver.velocity(sample_points)
        values = np.hypot(velocity[:, 0], velocity[:, 1])
        vector_grid = velocity.reshape(sample_height, sample_width, 2)
    values = values.reshape(sample_height, sample_width)
    x = (np.arange(image_width) + 0.5) * width_m / image_width
    y = (np.arange(image_height) + 0.5) * height_m / image_height
    horizontal = np.array([np.interp(x, sx, row) for row in values])
    interpolated = np.array([np.interp(y, sy, column) for column in horizontal.T]).T
    image = _colorize(interpolated, field, color_limit)

    # Use the actual panel contour, even when the field sampling grid is coarse.
    inside = np.zeros((image_height, image_width), dtype=bool)
    polygon = solver.polygon
    for (xa, ya), (xb, yb) in zip(polygon, np.roll(polygon, -1, axis=0)):
        rows = np.flatnonzero((ya > y) != (yb > y))
        if rows.size:
            crossings = xa + (y[rows] - ya) * (xb - xa) / (yb - ya)
            inside[rows] ^= x < crossings[:, None]
    if smoke is not None:
        segments, opacity = smoke
        pixel_segments = segments * [image_width / width_m, image_height / height_m]
        _draw_smoke(image, pixel_segments, opacity)
    elif overlay:
        _draw_panel_flow(
            image, inside, vector_grid, solver.wake_positions / [width_m, height_m],
            solver.wake_strengths, light_background=field == "vorticity",
        )
    image[inside] = (26, 29, 37)
    offsets = (height - image_height) // 2, (width - image_width) // 2
    top, left = offsets
    canvas = np.full((height, width, 3), 12, dtype=np.uint8)
    canvas[top:top + image_height, left:left + image_width] = image[::-1]
    return canvas


def video_encoder() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ValueError("ffmpeg is required for MP4 output. Install it or use --format png.")
    return ffmpeg


@contextmanager
def mp4_writer(
    ffmpeg: str, path: Path, width: int, height: int, fps: int
) -> Iterator[subprocess.Popen]:
    """Send RGB frames directly to the local encoder and report encode failures."""
    command = [
        ffmpeg, "-nostdin", "-loglevel", "error", "-f", "rawvideo",
        "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
        "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ]
    with tempfile.TemporaryFile() as errors:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors) as process:
            try:
                yield process
            except BaseException:
                process.kill()
                if process.stdin is not None:
                    try:
                        process.stdin.close()
                    except BrokenPipeError:
                        pass
                process.wait()
                errors.seek(0)
                details = errors.read().decode(errors="replace").strip()
                if details:
                    raise RuntimeError(f"FFmpeg failed: {details}")
                raise
            else:
                if process.stdin is not None:
                    try:
                        process.stdin.close()
                    except BrokenPipeError:
                        pass
                if process.wait():
                    errors.seek(0)
                    raise RuntimeError(f"FFmpeg failed: {errors.read().decode(errors='replace').strip()}")
