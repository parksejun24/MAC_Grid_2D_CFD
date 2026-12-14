import numpy as np

from macfluid import SimConfig, advect_dye, advect_velocity, make_state
from macfluid.advection import _clamp_world_positions, _trace_rk2
from macfluid.operators import cell_centered_velocity


def assert_no_penetration_boundaries(state):
    assert np.allclose(state.u[:, 0], 0.0)
    assert np.allclose(state.u[:, -1], 0.0)
    assert np.allclose(state.v[0, :], 0.0)
    assert np.allclose(state.v[-1, :], 0.0)


def _dye_centroid(state, config):
    mass = np.sum(state.dye[:, :, 0])
    xs = np.array([(i + 0.5) * config.dx for i in range(config.nx)])
    ys = np.array([(j + 0.5) * config.dy for j in range(config.ny)])
    cx = float(np.sum(state.dye[:, :, 0] * xs[None, :]) / mass)
    cy = float(np.sum(state.dye[:, :, 0] * ys[:, None]) / mass)
    return np.array([cx, cy]), mass


def test_scalar_dye_constant_velocity_moves_within_one_cell():
    config = SimConfig(nx=48, ny=48)
    state = make_state(config)
    for j in range(config.ny):
        for i in range(config.nx + 1):
            state.u[j, i] = 0.2
    state.dye[20:25, 14:19, 0] = 1.0
    before, mass_before = _dye_centroid(state, config)
    advect_dye(state, config, dt=0.1)
    after, mass_after = _dye_centroid(state, config)
    assert abs((after[0] - before[0]) - 0.02) <= config.dx
    assert abs(after[1] - before[1]) <= config.dy
    assert mass_after <= mass_before + 1e-10
    assert mass_after >= 0.9 * mass_before


def test_scalar_advection_preserves_finite_shape():
    config = SimConfig(nx=16, ny=16)
    state = make_state(config)
    state.dye[6:10, 6:10] = np.array([1.0, 0.5, 0.25])
    advect_dye(state, config, config.dt)
    assert state.dye.shape == (config.ny, config.nx, 3)
    assert np.all(np.isfinite(state.dye))
    assert np.min(state.dye) >= 0.0


def test_velocity_advection_dt_zero_preserves_interior():
    config = SimConfig(nx=16, ny=16)
    state = make_state(config)
    rng = np.random.default_rng(1)
    state.u[:, :] = rng.normal(size=state.u.shape)
    state.v[:, :] = rng.normal(size=state.v.shape)
    state.u[:, 0] = 0.0
    state.u[:, -1] = 0.0
    state.v[0, :] = 0.0
    state.v[-1, :] = 0.0
    old_u = state.u.copy()
    old_v = state.v.copy()
    advect_velocity(state, config, dt=0.0)
    assert np.allclose(state.u[:, 1:-1], old_u[:, 1:-1])
    assert np.allclose(state.v[1:-1, :], old_v[1:-1, :])
    assert_no_penetration_boundaries(state)


def test_velocity_advection_rotation_or_taylor_green_sanity():
    config = SimConfig(nx=32, ny=32)
    state = make_state(config)
    for j in range(config.ny):
        y = (j + 0.5) * config.dy
        for i in range(config.nx + 1):
            x = i * config.dx
            state.u[j, i] = np.sin(np.pi * x) * np.cos(np.pi * y)
    for j in range(config.ny + 1):
        y = j * config.dy
        for i in range(config.nx):
            x = (i + 0.5) * config.dx
            state.v[j, i] = -np.cos(np.pi * x) * np.sin(np.pi * y)
    before_u, before_v = cell_centered_velocity(state.u, state.v)
    max_before = float(np.max(np.sqrt(before_u**2 + before_v**2)))
    advect_velocity(state, config, dt=0.01)
    after_u, after_v = cell_centered_velocity(state.u, state.v)
    max_after = float(np.max(np.sqrt(after_u**2 + after_v**2)))
    assert np.all(np.isfinite(state.u))
    assert np.all(np.isfinite(state.v))
    assert max_after <= 1.25 * max_before + 1e-12


def test_velocity_advection_reapplies_boundaries():
    config = SimConfig(nx=16, ny=16)
    state = make_state(config)
    state.u.fill(1.0)
    state.v.fill(-1.0)
    advect_velocity(state, config, config.dt)
    assert_no_penetration_boundaries(state)


def test_clamp_world_positions_limits_outside_coordinates():
    values = np.array([-0.25, 0.25, 0.75, 1.25, 2.25])
    clamped = _clamp_world_positions(values, upper=1.0)
    assert np.allclose(clamped, np.array([0.0, 0.25, 0.75, 1.0, 1.0]))


def test_rk2_trace_on_solid_body_rotation():
    config = SimConfig(nx=16, ny=16)
    state = make_state(config)
    # dx/dt = -(y - 0.5), dy/dt = x - 0.5. The exact path is a circle.
    state.u[:] = -((np.arange(config.ny) + 0.5) * config.dy - 0.5)[:, None]
    state.v[:] = (np.arange(config.nx) + 0.5) * config.dx - 0.5
    offset = np.array([0.25, 0.0])
    x, y = (0.5 + offset)[:, None]

    errors = []
    for dt in (0.2, 0.1, -0.2):
        traced_x, traced_y, hits_wall = _trace_rk2(state.u, state.v, x, y, config, dt)
        traced = np.array([traced_x.item(), traced_y.item()])
        expected_midpoint_result = 0.5 + 0.25 * np.array([1.0 - dt**2 / 2.0, -dt])
        np.testing.assert_allclose(traced, expected_midpoint_result, atol=1e-14, rtol=0)
        assert not np.any(hits_wall)
        exact = 0.5 + 0.25 * np.array([np.cos(dt), -np.sin(dt)])
        errors.append(np.linalg.norm(traced - exact))
    # Halving dt should reduce the one-step trajectory error by about 2**3.
    assert errors[0] > 7 * errors[1]


def test_maccormack_corrects_a_half_cell_shift_and_limits_each_rgb_channel():
    config = SimConfig(nx=8, ny=8)
    state = make_state(config)
    dt = 0.25
    state.u.fill(0.5 * config.dx / dt)
    state.dye[:, :3] = [0.0, 1.0, 0.25]
    state.dye[:, 3:] = [1.0, 0.0, 0.25]

    advect_dye(state, config, dt)

    # The unlimited correction at column 2 would produce [-0.125, 1.125, 0.25].
    # Both donor cells there have the same RGB value, so the limiter restores it.
    np.testing.assert_allclose(state.dye[4, 2], [0.0, 1.0, 0.25])
    # At column 3, the correction sharpens the [0.5, 0.5, 0.25] predictor.
    np.testing.assert_allclose(state.dye[4, 3], [0.625, 0.375, 0.25])
    assert np.all((state.dye >= 0.0) & (state.dye <= 1.0))


def test_wall_clipped_reverse_trace_keeps_predictor():
    config = SimConfig(nx=8, ny=8)
    state = make_state(config)
    dt = 0.23
    state.u.fill(1.0)
    xs = (np.arange(config.nx) + 0.5) * config.dx
    state.dye[:, :, 0] = xs

    advect_dye(state, config, dt)

    # The forward pass samples an interior point. The reverse pass would exit
    # the right wall, so its error estimate must not change the predictor.
    np.testing.assert_allclose(state.dye[:, -1, 0], xs[-1] - dt)
