import numpy as np

from macfluid.smoke import SmokeTracers


def _constant(points: np.ndarray) -> np.ndarray:
    return np.broadcast_to([2.0, 0.0], points.shape)


def _far_body() -> np.ndarray:
    return np.array([[20, 0], [21, 0], [21, 1], [20, 1], [20, 0]])


def test_smoke_uses_velocities_at_both_times():
    smoke = SmokeTracers(3, 1.5, 0.3, 2.0)
    dt = 0.04
    prediction = smoke.predict(dt, _constant)
    first_emitters = smoke.positions.copy()
    smoke.correct(prediction, lambda p: np.broadcast_to([2.0, 1.0], p.shape), _far_body())
    np.testing.assert_allclose(
        smoke.positions - first_emitters,
        prediction.duration[:, None] * np.array([2.0, 0.5]),
    )


def test_smoke_discards_steps_crossing_solid_even_if_endpoint_is_outside():
    smoke = SmokeTracers(3, 1.5, 0.3, 2.0)
    prediction = smoke.predict(0.065, _constant)
    central_source = (prediction.positions[:, 1] > 0.65) & (prediction.positions[:, 1] < 0.85)
    x = prediction.positions[:, 0]
    crosses = central_source & (x + prediction.displacement[:, 0] >= 0.15)
    assert crosses.any()
    body = np.array([[0.15, 0.65], [0.16, 0.65], [0.16, 0.85], [0.15, 0.85], [0.15, 0.65]])
    smoke.correct(prediction, _constant, body)
    assert len(smoke.positions) == len(x) - np.count_nonzero(crosses)


def test_smoke_emission_intervals_break_up_repeating_pattern():
    smoke = SmokeTracers(3, 1.5, 0.3, 2.0)
    dt = 0.035
    intervals = []
    for _ in range(8):
        before = smoke.next_release.copy()
        prediction = smoke.predict(dt, _constant)
        smoke.correct(prediction, _constant, _far_body())
        changed = smoke.next_release > before
        intervals.extend((smoke.next_release[changed] - before[changed]).tolist())
    assert np.ptp(intervals) > 0.5 * smoke.period


def test_streak_segments_join_consecutive_releases_and_skip_obstacles():
    smoke = SmokeTracers(3, 1.5, 0.3, 2.0)
    y = smoke.emitters[0, 1]
    smoke.positions = np.array([[2.0, y], [1.8, y], [1.4, y], [1.2, y]])
    smoke.source = np.zeros(4, dtype=int)
    smoke.sequence = np.array([0, 1, 3, 4])
    smoke.strength = np.ones(4)
    smoke.release_count[0] = 5
    segments, _ = smoke.streak_segments(_far_body())
    endpoints = np.column_stack((segments[::8, 0, 0], segments[7::8, 1, 0]))
    np.testing.assert_allclose(endpoints, [[2, 1.8], [1.4, 1.2], [1.2, smoke.emitters[0, 0]]])
    body = np.array([[1.25, y-0.1], [1.3, y-0.1], [1.3, y+0.1], [1.25, y+0.1], [1.25, y-0.1]])
    visible, _ = smoke.streak_segments(body)
    visible_endpoints = np.column_stack((visible[::8, 0, 0], visible[7::8, 1, 0]))
    np.testing.assert_allclose(visible_endpoints, endpoints[[0, 2]])


def test_streak_curve_uses_a_smooth_tangent_between_tracers():
    smoke = SmokeTracers(3, 1.5, 0.3, 2.0)
    smoke.positions = np.array([[2.0, 0.2], [1.5, 0.5], [1.0, 0.55]])
    smoke.source = np.zeros(3, dtype=int)
    smoke.sequence = np.arange(3)
    smoke.strength = np.ones(3)
    smoke.release_count[0] = 4
    segments, _ = smoke.streak_segments(_far_body())
    np.testing.assert_allclose(segments[7, 1], smoke.positions[1])
    np.testing.assert_allclose(segments[8, 0], smoke.positions[1])
    assert segments[3, 1, 1] > 0.35
