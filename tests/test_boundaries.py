import numpy as np

from macfluid import SimConfig, apply_boundaries, apply_mouse_force, advect_velocity, make_state, project


def assert_no_penetration_boundaries(state):
    assert np.allclose(state.u[:, 0], 0.0)
    assert np.allclose(state.u[:, -1], 0.0)
    assert np.allclose(state.v[0, :], 0.0)
    assert np.allclose(state.v[-1, :], 0.0)


def test_closed_wall_normal_velocity_zero():
    config = SimConfig(nx=16, ny=16)
    state = make_state(config)
    state.u.fill(2.0)
    state.v.fill(-3.0)
    apply_boundaries(state, config)
    assert_no_penetration_boundaries(state)


def test_closed_wall_keeps_adjacent_velocity_unchanged():
    config = SimConfig(nx=16, ny=16)
    state = make_state(config)
    state.u[:, 1] = -2.0
    state.u[:, -2] = 3.0
    state.v[1, :] = -4.0
    state.v[-2, :] = 5.0
    apply_boundaries(state, config)
    assert_no_penetration_boundaries(state)
    assert np.allclose(state.u[:, 1], -2.0)
    assert np.allclose(state.u[:, -2], 3.0)
    assert np.allclose(state.v[1, :], -4.0)
    assert np.allclose(state.v[-2, :], 5.0)


def test_boundary_after_force_advection_projection():
    config = SimConfig(nx=16, ny=16, pressure_iterations=120)
    state = make_state(config)
    apply_mouse_force(
        state,
        config,
        np.array([0.5, 0.5]),
        np.array([1.0, -0.7]),
        radius=0.12,
        strength=8.0,
        dt=config.dt,
    )
    advect_velocity(state, config, config.dt)
    project(state, config, config.dt)
    assert_no_penetration_boundaries(state)
