"""Unsteady inviscid vortex-panel model for a sharp trailing-edge section.

Angles use the screen convention: positive degrees rotate clockwise. The input
outline starts and ends at the trailing edge and follows the upper surface first.
"""
from __future__ import annotations

import math

import numpy as np


class VortexPanelSolver:
    def __init__(
        self, polygon: np.ndarray, pivot: tuple[float, float], chord: float, speed: float,
        *, panels: int = 80,
    ) -> None:
        outline = np.asarray(polygon, dtype=float)
        if outline.ndim != 2 or outline.shape[1] != 2 or len(outline) < 5:
            raise ValueError("airfoil needs an ordered, closed two-dimensional outline")
        if not np.all(np.isfinite(outline)) or not np.allclose(outline[0], outline[-1]):
            raise ValueError("airfoil outline must be finite and close at the trailing edge")
        if not np.isfinite(chord) or chord <= 0 or not np.isfinite(speed) or speed <= 0:
            raise ValueError("chord and speed must be positive and finite")
        if not isinstance(panels, int) or panels < 8:
            raise ValueError("panels must be an integer of at least eight")
        # Retain the leading edge and trailing edge while keeping dense solves affordable.
        indices = np.unique(np.rint(np.linspace(0, len(outline) - 1, min(panels + 1, len(outline)))).astype(int))
        self.reference = outline[indices]
        self.pivot = np.asarray(pivot, dtype=float)
        self.chord = float(chord)
        self.speed = float(speed)
        self.polygon = self.reference.copy()
        self.wake_positions = np.empty((0, 2), dtype=float)
        self.wake_strengths = np.empty(0, dtype=float)
        self.strengths = np.zeros(len(self.reference), dtype=float)
        self.bound_circulation = 0.0
        self.core = 0.018 * chord
        self.angle = 0.0
        self.angular_velocity = 0.0
        self._geometry()
        self._normal_influence = np.einsum(
            "qkc,qc->qk", self._panel_basis(self.centers), self.normal
        )
        self._circulation_weights = np.pad(self.lengths / 2, (0, 1)) + np.pad(
            self.lengths / 2, (1, 0)
        )
        kutta_row = np.zeros(len(self.reference))
        kutta_row[[0, -1]] = 1.0
        try:
            self._surface_inverse = np.linalg.inv(np.vstack((self._normal_influence, kutta_row)))
        except np.linalg.LinAlgError as error:
            raise RuntimeError("vortex panel influence system is singular") from error

    def _geometry(self) -> None:
        segments = np.diff(self.polygon, axis=0)
        self.lengths = np.linalg.norm(segments, axis=1)
        if np.any(self.lengths <= 1e-10 * self.chord):
            raise ValueError("airfoil outline contains a zero-length panel")
        self.tangent = segments / self.lengths[:, None]
        self.normal = np.column_stack((self.tangent[:, 1], -self.tangent[:, 0]))
        self.centers = (self.polygon[:-1] + self.polygon[1:]) * 0.5

    def _panel_basis(self, points: np.ndarray) -> np.ndarray:
        """Velocity at query points per unit nodal strength, with exact line integrals."""
        query = np.asarray(points, dtype=float).reshape(-1, 2)
        basis = np.zeros((len(query), len(self.polygon), 2), dtype=float)
        for j, (start, tangent, length) in enumerate(zip(self.polygon[:-1], self.tangent, self.lengths)):
            displacement = query - start
            x = tangent[0] * displacement[:, 0] + tangent[1] * displacement[:, 1]
            y = tangent[0] * displacement[:, 1] - tangent[1] * displacement[:, 0]
            # Offset only points on the panel to select the fluid-side limit.
            y = np.where(np.abs(y) < 1e-11 * self.chord, np.where(y <= 0, -1, 1) * 1e-11 * self.chord, y)
            left = x * x + y * y
            right = (x - length) ** 2 + y * y
            angle = np.arctan2(x, y) - np.arctan2(x - length, y)
            angle = (angle + np.pi) % (2 * np.pi) - np.pi
            integral_0 = angle / y
            integral_j = 0.5 * np.log(left / right)
            integral_s = x * integral_0 - integral_j
            integral_sj = x * integral_j - length + y * y * integral_0
            local_u_0 = -y * (integral_0 - integral_s / length) / (2 * np.pi)
            local_v_0 = (integral_j - integral_sj / length) / (2 * np.pi)
            local_u_1 = -y * integral_s / length / (2 * np.pi)
            local_v_1 = integral_sj / length / (2 * np.pi)
            basis[:, j, 0] += local_u_0 * tangent[0] - local_v_0 * tangent[1]
            basis[:, j, 1] += local_u_0 * tangent[1] + local_v_0 * tangent[0]
            basis[:, j + 1, 0] += local_u_1 * tangent[0] - local_v_1 * tangent[1]
            basis[:, j + 1, 1] += local_u_1 * tangent[1] + local_v_1 * tangent[0]
        return basis

    def _wake_velocity(
        self, points: np.ndarray, exclude_self: bool = False,
        sources: np.ndarray | None = None,
    ) -> np.ndarray:
        query = np.asarray(points, dtype=float).reshape(-1, 2)
        result = np.zeros_like(query)
        if len(self.wake_strengths) == 0:
            return result
        positions = self.wake_positions if sources is None else sources
        for start in range(0, len(query), 4096):
            part = query[start:start + 4096]
            dx = part[:, None, 0] - positions[:, 0]
            dy = part[:, None, 1] - positions[:, 1]
            radius2 = dx * dx + dy * dy + self.core**2
            if exclude_self:
                rows = np.arange(start, min(start + 4096, len(query)))
                valid = rows < len(positions)
                radius2[rows[valid] - start, rows[valid]] = np.inf
            coefficient = self.wake_strengths[None, :] / (2 * np.pi * radius2)
            result[start:start + 4096, 0] = -np.sum(coefficient * dy, axis=1)
            result[start:start + 4096, 1] = np.sum(coefficient * dx, axis=1)
        return result

    def velocity(self, points: np.ndarray) -> np.ndarray:
        query = np.asarray(points, dtype=float).reshape(-1, 2)
        result = np.empty_like(query)
        for start in range(0, len(query), 4096):
            part = query[start:start + 4096]
            result[start:start + 4096] = [self.speed, 0.0]
            result[start:start + 4096] += np.einsum("qkc,k->qc", self._panel_basis(part), self.strengths)
        return result + self._wake_velocity(query)

    def vorticity(self, points: np.ndarray) -> np.ndarray:
        query = np.asarray(points, dtype=float).reshape(-1, 2)
        result = np.zeros(len(query))
        for start in range(0, len(query), 4096):
            part = query[start:start + 4096]
            dx = part[:, None, 0] - self.wake_positions[:, 0]
            dy = part[:, None, 1] - self.wake_positions[:, 1]
            radius2 = dx * dx + dy * dy
            result[start:start + 4096] = np.sum(
                self.wake_strengths[None, :] * self.core**2
                / (np.pi * (radius2 + self.core**2) ** 2), axis=1
            )
        return result

    def step(self, dt: float, *, angle: float, angular_velocity: float) -> dict[str, float]:
        if not all(np.isfinite(v) for v in (dt, angle, angular_velocity)) or dt < 0:
            raise ValueError("time step and pose must be finite, with nonnegative time step")
        if dt and len(self.wake_strengths):
            start = self.wake_positions.copy()
            bound_first = np.einsum(
                "qkc,k->qc", self._panel_basis(start), self.strengths
            )
            first = [self.speed, 0.0] + bound_first + self._wake_velocity(start, exclude_self=True)
            midpoint = start + 0.5 * dt * first
            bound_second = np.einsum(
                "qkc,k->qc", self._panel_basis(midpoint), self.strengths
            )
            second = (
                [self.speed, 0.0] + bound_second
                + self._wake_velocity(midpoint, exclude_self=True, sources=midpoint)
            )
            self.wake_positions = start + dt * second
        radians = np.deg2rad(angle)
        rate = np.deg2rad(angular_velocity)
        rotation = np.array([[np.cos(radians), np.sin(radians)], [-np.sin(radians), np.cos(radians)]])
        self.polygon = (self.reference - self.pivot) @ rotation.T + self.pivot
        self.angle = angle
        self.angular_velocity = angular_velocity
        self._geometry()
        # A nascent wake vortex is coupled into the normal equations.
        trailing_edge = self.polygon[0]
        release = trailing_edge + np.array([max(0.02 * self.chord, self.speed * dt * 0.5), 0.0])
        release_delta = self.centers - release
        release_radius2 = np.sum(release_delta**2, axis=1) + self.core**2
        release_velocity = np.column_stack((-release_delta[:, 1], release_delta[:, 0])) / (2 * np.pi * release_radius2[:, None])
        wake_normal = np.sum(release_velocity * self.normal, axis=1)
        arm = self.centers - self.pivot
        wall_velocity = np.column_stack((rate * arm[:, 1], -rate * arm[:, 0]))
        existing = self._wake_velocity(self.centers)
        rhs = np.sum((wall_velocity - existing - [self.speed, 0.0]) * self.normal, axis=1)
        # A rigid rotation leaves the bound influence and Kutta row unchanged.
        # Superpose the unit wake response, then solve its strength from Kelvin.
        base = self._surface_inverse @ np.append(rhs, 0.0)
        wake_response = self._surface_inverse @ np.append(wake_normal, 0.0)
        denominator = 1.0 - self._circulation_weights @ wake_response
        if abs(denominator) < 1e-12:
            raise RuntimeError("coupled surface and wake circulation system is singular")
        shed = float((-np.sum(self.wake_strengths) - self._circulation_weights @ base) / denominator)
        self.strengths = base - shed * wake_response
        self.bound_circulation = float(self._circulation_weights @ self.strengths)
        self.wake_positions = np.vstack((self.wake_positions, release))
        self.wake_strengths = np.append(self.wake_strengths, shed)
        residual = self._normal_influence @ self.strengths + wake_normal * shed - rhs
        return {
            "bound_circulation": self.bound_circulation,
            "wake_circulation": float(np.sum(self.wake_strengths)),
            "total_circulation": self.bound_circulation + float(np.sum(self.wake_strengths)),
            "new_wake_circulation": shed,
            "boundary_normal_residual": float(np.max(np.abs(residual))),
            "kutta_residual": float(self.strengths[0] + self.strengths[-1]),
            "wake_vortices": float(len(self.wake_strengths)),
        }
