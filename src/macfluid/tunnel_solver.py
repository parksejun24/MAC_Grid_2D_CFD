"""Offline two-dimensional MAC wind tunnel with an immersed polygon boundary."""
from __future__ import annotations

import math

import numpy as np

from .config import SimConfig
from .operators import compute_divergence
from .sampling import sample_u_many, sample_v_many, sample_velocity_many
from .state import FluidState, make_state


def _inside_polygon(x: np.ndarray, y: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Vectorized even-odd fill rule at arbitrary grid sample locations."""
    bounds = (
        (x >= np.min(polygon[:, 0])) & (x <= np.max(polygon[:, 0]))
        & (y >= np.min(polygon[:, 1])) & (y <= np.max(polygon[:, 1]))
    )
    inside = np.zeros(x.shape, dtype=bool)
    if not np.any(bounds):
        return inside
    px, py = x[bounds], y[bounds]
    selected = np.zeros(px.shape, dtype=bool)
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        crosses = (a[1] > py) != (b[1] > py)
        x_cross = a[0] + (py - a[1]) * (b[0] - a[0]) / (
            b[1] - a[1] if b[1] != a[1] else 1.0
        )
        selected ^= crosses & (px < x_cross)
    inside[bounds] = selected
    return inside


def _solve_pressure(
    initial: np.ndarray,
    rhs: np.ndarray,
    diagonal: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    iterations: int,
) -> np.ndarray:
    """Solve the positive pressure system with diagonally preconditioned CG."""
    def apply(values: np.ndarray) -> np.ndarray:
        result = diagonal * values
        result[:, :-1] -= values[:, 1:] * right
        result[:, 1:] -= values[:, :-1] * right
        result[:-1, :] -= values[1:, :] * up
        result[1:, :] -= values[:-1, :] * up
        return result

    pressure = initial.copy()
    residual = rhs - apply(pressure)
    tolerance = max(1e-12, 1e-7 * float(np.max(np.abs(rhs))))
    inverse_diagonal = 1.0 / diagonal
    direction = residual * inverse_diagonal
    norm = float(np.sum(residual * direction))
    for _ in range(iterations):
        if np.max(np.abs(residual)) <= tolerance:
            break
        image = apply(direction)
        denominator = float(np.sum(direction * image))
        if not np.isfinite(denominator) or denominator <= 0.0:
            raise RuntimeError("wind tunnel pressure system has no convergent search direction")
        scale = norm / denominator
        pressure += scale * direction
        residual -= scale * image
        preconditioned = residual * inverse_diagonal
        next_norm = float(np.sum(residual * preconditioned))
        direction = preconditioned + (next_norm / norm) * direction
        norm = next_norm
    return pressure


class TunnelSolver:
    """Open-inlet, fixed-pressure-outlet, slip-wall tunnel on square MAC cells.

    Polygon edges are represented by cell-center occupancy. Boundary fluxes use
    face velocities of a rigid rotating body, with a stair-step geometric error.
    """

    def __init__(
        self,
        config: SimConfig,
        speed: float,
        polygon: np.ndarray | None = None,
        pivot: tuple[float, float] | None = None,
    ) -> None:
        if not np.isfinite(speed) or speed <= 0:
            raise ValueError("inlet speed must be finite and positive")
        self.config = config
        self.speed = float(speed)
        self.polygon = None if polygon is None else np.asarray(polygon, dtype=float)
        if self.polygon is not None:
            if (self.polygon.ndim != 2 or self.polygon.shape[1] != 2 or
                    len(self.polygon) < 3 or not np.all(np.isfinite(self.polygon))):
                raise ValueError("polygon must contain at least three finite xy points")
        if pivot is None:
            pivot = (config.width / 2, config.height / 2)
            if self.polygon is not None:
                pivot = tuple(np.mean(self.polygon, axis=0))
        self.pivot = np.asarray(pivot, dtype=float)
        if self.pivot.shape != (2,) or not np.all(np.isfinite(self.pivot)):
            raise ValueError("pivot must be a finite xy point")
        self.state: FluidState = make_state(config)
        self.state.u.fill(self.speed)
        self.solid = np.zeros((config.ny, config.nx), dtype=bool)
        self._angle = 0.0
        self._update_solid(0.0)
        self._apply_faces(0.0)

    def _rotated_polygon(self, angle: float) -> np.ndarray | None:
        if self.polygon is None:
            return None
        theta = math.radians(angle)
        rotation = np.array([[math.cos(theta), -math.sin(theta)],
                             [math.sin(theta), math.cos(theta)]])
        return (self.polygon - self.pivot) @ rotation.T + self.pivot

    def _update_solid(self, angle: float) -> None:
        if angle == self._angle and self.polygon is not None and np.any(self.solid):
            return
        polygon = self._rotated_polygon(angle)
        if polygon is None:
            return
        if (np.min(polygon[:, 0]) <= self.config.dx or
                np.max(polygon[:, 0]) >= self.config.width - self.config.dx or
                np.min(polygon[:, 1]) <= self.config.dy or
                np.max(polygon[:, 1]) >= self.config.height - self.config.dy):
            raise ValueError("polygon must remain inside the tunnel with one cell clearance")
        x, y = np.meshgrid(
            (np.arange(self.config.nx) + 0.5) * self.config.dx,
            (np.arange(self.config.ny) + 0.5) * self.config.dy,
        )
        new_solid = _inside_polygon(x, y, polygon)
        if not np.any(new_solid):
            raise ValueError("polygon is smaller than the selected grid resolution")
        newly_fluid = self.solid & ~new_solid
        self.state.pressure[newly_fluid] = 0.0
        self.state.dye[newly_fluid] = 0.0
        self.solid = new_solid
        self._angle = angle

    def _face_masks(self) -> tuple[np.ndarray, np.ndarray]:
        u_solid = self.solid[:, :-1] | self.solid[:, 1:]
        v_solid = self.solid[:-1, :] | self.solid[1:, :]
        return u_solid, v_solid

    def _apply_faces(self, angular_velocity: float) -> None:
        u_solid, v_solid = self._face_masks()
        u = self.state.u
        v = self.state.v
        u[:, 0] = self.speed
        v[0, :] = 0.0
        v[-1, :] = 0.0
        omega = math.radians(angular_velocity)
        u_y = (np.arange(self.config.ny) + 0.5) * self.config.dy
        v_x = (np.arange(self.config.nx) + 0.5) * self.config.dx
        u_wall = np.broadcast_to(-omega * (u_y[:, None] - self.pivot[1]), u_solid.shape)
        v_wall = np.broadcast_to(omega * (v_x[None, :] - self.pivot[0]), v_solid.shape)
        u[:, 1:-1][u_solid] = u_wall[u_solid]
        v[1:-1, :][v_solid] = v_wall[v_solid]
        # Right boundary remains free to carry pressure-corrected outflow.

    def safe_dt(self, cfl: float = 0.5, angular_velocity: float = 0.0) -> float:
        if not 0 < cfl <= 1:
            raise ValueError("cfl must be in (0, 1]")
        radius = 0.0
        if self.polygon is not None:
            radius = float(np.max(np.linalg.norm(self.polygon - self.pivot, axis=1)))
        speed = max(
            self.speed, float(np.max(np.abs(self.state.u))), float(np.max(np.abs(self.state.v)))
        ) + abs(math.radians(angular_velocity)) * radius
        return cfl * self.config.h / max(speed, 1e-12)

    def set_pose(self, angle: float, angular_velocity: float = 0.0) -> None:
        """Set the polygon's CCW angle and wall velocity before an output frame."""
        if not np.isfinite(angle) or not np.isfinite(angular_velocity):
            raise ValueError("angle and angular_velocity must be finite")
        self._update_solid(angle)
        self._apply_faces(angular_velocity)

    def _advect(self, dt: float) -> None:
        """Midpoint semi-Lagrangian advection with solid-crossing rejection."""
        c = self.config
        polygon = self._rotated_polygon(self._angle)
        old_u, old_v = self.state.u.copy(), self.state.v.copy()
        for field, out, offset_x, offset_y, sample in (
            (old_u, self.state.u_next, 0.0, 0.5, sample_u_many),
            (old_v, self.state.v_next, 0.5, 0.0, sample_v_many),
        ):
            ny, nx = field.shape
            x, y = np.meshgrid((np.arange(nx) + offset_x) * c.dx,
                               (np.arange(ny) + offset_y) * c.dy)
            ux, vy = sample_velocity_many(old_u, old_v, x, y, c)
            mx = np.clip(x - 0.5 * dt * ux, 0, c.width)
            my = np.clip(y - 0.5 * dt * vy, 0, c.height)
            ux, vy = sample_velocity_many(old_u, old_v, mx, my, c)
            dx = np.clip(x - dt * ux, 0, c.width)
            dy = np.clip(y - dt * vy, 0, c.height)
            crossed = np.zeros(x.shape, dtype=bool)
            if polygon is not None:
                crossed = _inside_polygon(mx, my, polygon) | _inside_polygon(dx, dy, polygon)
                for fraction in (0.25, 0.75):
                    crossed |= _inside_polygon(x + fraction * (dx - x),
                                               y + fraction * (dy - y), polygon)
            out[:] = np.where(crossed, field, sample(field, dx, dy, c))
        self.state.u[:] = self.state.u_next
        self.state.v[:] = self.state.v_next

    def _project(self, dt: float, angular_velocity: float) -> tuple[float, float]:
        c = self.config
        self._apply_faces(angular_velocity)
        divergence = compute_divergence(self.state.u, self.state.v, c)
        divergence[self.solid] = 0.0
        before = float(np.max(np.abs(divergence)))
        fluid = ~self.solid
        right = fluid[:, :-1] & fluid[:, 1:]
        up = fluid[:-1, :] & fluid[1:, :]
        count = np.zeros_like(divergence)
        count[:, :-1] += right
        count[:, 1:] += right
        count[:-1, :] += up
        count[1:, :] += up
        # The pressure outlet is half a cell from the last pressure sample.
        count[:, -1] += 2.0 * fluid[:, -1]
        rhs = c.rho / dt * divergence * c.h * c.h
        p = self.state.pressure.copy()
        # Solid and isolated cells have no pressure-corrected faces.
        inactive = count == 0.0
        p[inactive] = 0.0
        rhs[inactive] = 0.0
        p = _solve_pressure(p, -rhs, np.maximum(count, 1.0), right, up, c.pressure_iterations)
        self.state.pressure[:] = p
        u_internal = self.state.u[:, 1:-1]
        v_internal = self.state.v[1:-1, :]
        u_internal[right] -= dt / c.rho / c.dx * (p[:, 1:] - p[:, :-1])[right]
        v_internal[up] -= dt / c.rho / c.dy * (p[1:, :] - p[:-1, :])[up]
        self.state.u[:, -1] -= dt / c.rho * (0.0 - p[:, -1]) / (0.5 * c.dx)
        self._apply_faces(angular_velocity)
        self.state.divergence[:] = compute_divergence(self.state.u, self.state.v, c)
        self.state.divergence[self.solid] = 0.0
        after = float(np.max(np.abs(self.state.divergence)))
        return before, after

    def step(
        self, dt: float, angle: float = 0.0, angular_velocity: float = 0.0
    ) -> dict[str, float]:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        if not np.isfinite(angle) or not np.isfinite(angular_velocity):
            raise ValueError("angle and angular_velocity must be finite")
        if dt > self.safe_dt(angular_velocity=angular_velocity) * 1.000001:
            raise ValueError("dt exceeds the tunnel CFL limit; use safe_dt()")
        self._update_solid(angle)
        self._apply_faces(angular_velocity)
        self._advect(dt)
        before, after = self._project(dt, angular_velocity)
        return {"projection_before": before, "projection_after": after,
                "inlet_flux": float(np.sum(self.state.u[:, 0]) * self.config.dy),
                "outlet_flux": float(np.sum(self.state.u[:, -1]) * self.config.dy)}
