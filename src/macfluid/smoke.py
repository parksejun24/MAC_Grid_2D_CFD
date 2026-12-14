"""Passive smoke tracers in a time-dependent airfoil velocity field."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class _Prediction:
    positions: np.ndarray
    displacement: np.ndarray
    duration: np.ndarray


def _hits_body(start: np.ndarray, end: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Reject tracer steps that cross the contour or end inside it."""
    hits = np.zeros(len(start), dtype=bool)
    candidates = np.all(
        (np.maximum(start, end) >= polygon.min(axis=0))
        & (np.minimum(start, end) <= polygon.max(axis=0)), axis=1,
    )
    if not candidates.any():
        return hits

    def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    a = polygon[:-1]
    b = polygon[1:]
    p = start[candidates, None]
    q = end[candidates, None]
    edge = b - a
    movement = q - p
    denominator = cross(movement, edge)
    nonparallel = denominator != 0
    safe = np.where(nonparallel, denominator, 1.0)
    along_movement = cross(a - p, edge) / safe
    along_edge = cross(a - p, movement) / safe
    crossed = np.any(
        nonparallel & (0 <= along_movement) & (along_movement <= 1)
        & (0 <= along_edge) & (along_edge <= 1), axis=1,
    )
    y = q[..., 1]
    spans_y = (a[:, 1] > y) != (b[:, 1] > y)
    dy = np.where(spans_y, edge[:, 1], 1.0)
    crossing_x = a[:, 0] + (y - a[:, 1]) * edge[:, 0] / dy
    inside = np.count_nonzero(spans_y & (q[..., 0] < crossing_x), axis=1) % 2 == 1
    hits[candidates] = crossed | inside
    return hits


class SmokeTracers:
    """Release passive particles upstream and connect them into streaklines."""

    def __init__(self, width: float, height: float, chord: float, speed: float) -> None:
        self.bounds = np.array([width, height])
        outer = min(2.2 * chord, 0.44 * height)
        offsets = np.geomspace(min(0.05 * chord, 0.15 * outer), outer, 18)
        y = 0.5 * height + np.concatenate((-offsets[::-1], offsets))
        self.emitters = np.column_stack((np.full_like(y, 0.035 * width), y))
        self.period = max(0.62 * chord, width / 24) / speed
        self.next_release = self.period * (np.arange(len(y)) * 0.61803398875 % 1)
        self.release_count = np.zeros(len(y), dtype=int)
        self.rng = np.random.default_rng(2412)
        self.lifetime = 2.5 * width / speed
        self.time = 0.0
        self.age = np.empty(0)
        self.positions = np.empty((0, 2))
        self.source = np.empty(0, dtype=int)
        self.sequence = np.empty(0, dtype=int)
        self.strength = np.empty(0)

    def predict(self, dt: float, velocity: Callable[[np.ndarray], np.ndarray]) -> _Prediction:
        """Sample velocities before the flow solver advances to the next time."""
        self.time += dt
        release = self.next_release <= self.time
        birth = self.next_release[release]
        new_duration = np.clip(self.time - birth, 0, dt)
        # Break the repeating pattern that can look like backward motion when filmed.
        # The shortest interval still exceeds the panel solver's step cap of 0.25 c/U.
        self.next_release[release] += self.period * self.rng.uniform(0.55, 1.45, release.sum())
        if release.any():
            source = np.flatnonzero(release)
            self.positions = np.concatenate((self.positions, self.emitters[source]))
            self.source = np.concatenate((self.source, source))
            self.sequence = np.concatenate((self.sequence, self.release_count[source]))
            self.release_count[source] += 1
            self.age = np.concatenate((self.age, np.zeros(len(source))))
            phase = birth / self.period + 0.19 * source
            tone = 0.67 + 0.12 * np.sin(phase * 0.63) + 0.07 * np.sin(phase * 0.21)
            self.strength = np.concatenate((self.strength, tone))

        duration = np.concatenate((np.full(len(self.positions) - len(new_duration), dt), new_duration))
        start = self.positions
        displacement = duration[:, None] * velocity(start) if len(start) else start.copy()
        return _Prediction(start, displacement, duration)

    def correct(
        self, prediction: _Prediction, velocity: Callable[[np.ndarray], np.ndarray], polygon: np.ndarray,
    ) -> None:
        """Finish a Heun step using the new flow field and cull invalid particles."""
        start = prediction.positions
        if not len(start):
            return
        estimate = start + prediction.displacement
        mask = ~_hits_body(start, estimate, polygon)
        final = estimate.copy()
        final[mask] = start[mask] + 0.5 * (
            prediction.displacement[mask] + prediction.duration[mask, None] * velocity(estimate[mask])
        )
        self.age += prediction.duration
        keep = (
            mask & np.all(np.isfinite(final) & (final >= 0) & (final < self.bounds), axis=1)
            & (self.age < self.lifetime) & ~_hits_body(start, final, polygon)
        )
        self.positions = final[keep]
        self.age = self.age[keep]
        self.source = self.source[keep]
        self.sequence = self.sequence[keep]
        self.strength = self.strength[keep]

    def streak_segments(self, polygon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Join consecutive surviving releases from the same fixed emitter."""
        order = np.lexsort((self.sequence, self.source))
        before, after = order[:-1], order[1:]
        adjacent = (
            (self.source[before] == self.source[after])
            & (self.sequence[before] + 1 == self.sequence[after])
        )
        latest = order[self.sequence[order] + 1 == self.release_count[self.source[order]]]
        vertices = np.concatenate((self.positions, self.emitters[self.source[latest]]))
        strength = np.concatenate((self.strength, np.full(len(latest), 0.58)))
        first = np.concatenate((before[adjacent], latest))
        second = np.concatenate((after[adjacent], np.arange(len(self.positions), len(vertices))))
        fluid = ~_hits_body(vertices[first], vertices[second], polygon)
        first, second = first[fluid], second[fluid]
        start, end = vertices[first], vertices[second]
        secant = end - start

        # Share a limited tangent across neighboring segments. A component that
        # changes sign flattens at the sample, so the curve cannot overshoot it.
        incoming = np.zeros_like(vertices)
        outgoing = np.zeros_like(vertices)
        incoming[second] = secant
        outgoing[first] = secant
        has_incoming = np.zeros(len(vertices), dtype=bool)
        has_outgoing = np.zeros(len(vertices), dtype=bool)
        has_incoming[second] = True
        has_outgoing[first] = True
        shared = incoming * outgoing > 0
        tangent = np.divide(
            2 * incoming * outgoing, incoming + outgoing,
            out=np.zeros_like(vertices), where=shared,
        )
        left = np.where(has_incoming[first, None], tangent[first], secant)
        right = np.where(has_outgoing[second, None], tangent[second], secant)
        t = np.linspace(0, 1, 9)[None, :, None]
        linear = start[:, None] + t * secant[:, None]
        points = linear + t * (1 - t) * (
            (1 - t) * (left - secant)[:, None] - t * (right - secant)[:, None]
        )
        crosses = _hits_body(
            points[:, :-1].reshape(-1, 2), points[:, 1:].reshape(-1, 2), polygon,
        ).reshape(len(first), 8).any(axis=1)
        points[crosses] = linear[crosses]
        tone = strength[first, None] * (1 - t[..., 0]) + strength[second, None] * t[..., 0]
        segments = np.stack((points[:, :-1], points[:, 1:]), axis=2).reshape(-1, 2, 2)
        opacity = np.stack((tone[:, :-1], tone[:, 1:]), axis=2).reshape(-1, 2)
        return segments, opacity
