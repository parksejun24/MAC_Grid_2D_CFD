import numpy as np

from macfluid import SimConfig, compute_divergence, make_state, project, solve_pressure_jacobi
from macfluid.pressure import subtract_pressure_gradient


def test_analytic_divergence_u_x_v_minus_y_near_zero():
    config = SimConfig(nx=32, ny=32)
    state = make_state(config)
    for j in range(config.ny):
        for i in range(config.nx + 1):
            state.u[j, i] = i * config.dx
    for j in range(config.ny + 1):
        for i in range(config.nx):
            state.v[j, i] = -j * config.dy
    divergence = compute_divergence(state.u, state.v, config)
    assert np.max(np.abs(divergence[2:-2, 2:-2])) <= 1e-10


def test_divergence_formula_explicit_faces():
    config = SimConfig(nx=4, ny=4)
    u = np.zeros((config.ny, config.nx + 1))
    v = np.zeros((config.ny + 1, config.nx))
    u[2, 3] = 7.0
    u[2, 2] = 2.0
    v[3, 2] = -1.0
    v[2, 2] = 4.0
    divergence = compute_divergence(u, v, config)
    expected = (7.0 - 2.0) / config.dx + (-1.0 - 4.0) / config.dy
    assert divergence[2, 2] == expected


def test_pressure_jacobi_rhs_scaling_mean_and_neumann():
    config = SimConfig(nx=16, ny=16, rho=2.0, pressure_iterations=80)
    divergence = np.zeros((config.ny, config.nx))
    divergence[7, 7] = 4.0
    divergence[8, 8] = -4.0
    pressure = np.zeros_like(divergence)
    solve_pressure_jacobi(pressure, divergence, config, dt=0.02)
    assert np.all(np.isfinite(pressure))
    assert abs(float(np.mean(pressure))) <= 1e-12
    assert np.allclose(pressure[:, 0], pressure[:, 1])
    assert np.allclose(pressure[:, -1], pressure[:, -2])
    assert np.allclose(pressure[0, :], pressure[1, :])
    assert np.allclose(pressure[-1, :], pressure[-2, :])
    assert pressure[7, 7] < pressure[8, 8]


def test_pressure_gradient_subtraction_sign():
    config = SimConfig(nx=8, ny=8, rho=2.0)
    state = make_state(config)
    for j in range(config.ny):
        for i in range(config.nx):
            state.pressure[j, i] = 3.0 * i * config.dx + 5.0 * j * config.dy
    subtract_pressure_gradient(state.u, state.v, state.pressure, config, dt=0.1)
    assert np.allclose(state.u[:, 1:-1], -0.1 / 2.0 * 3.0)
    assert np.allclose(state.v[1:-1, :], -0.1 / 2.0 * 5.0)


def test_projection_reduces_deliberate_divergence_by_10x():
    config = SimConfig(nx=32, ny=32, pressure_iterations=800)
    state = make_state(config)
    for j in range(config.ny):
        y = (j + 0.5) * config.dy
        for i in range(config.nx + 1):
            x = i * config.dx
            state.u[j, i] = np.sin(np.pi * x) * np.sin(np.pi * y)
    before = np.max(np.abs(compute_divergence(state.u, state.v, config)[2:-2, 2:-2]))
    project(state, config, config.dt)
    after = np.max(np.abs(compute_divergence(state.u, state.v, config)[2:-2, 2:-2]))
    assert before > 1.0
    assert after <= 0.1 * before


def test_projection_preserves_finite_shapes_and_boundaries():
    config = SimConfig(nx=16, ny=16, pressure_iterations=160)
    state = make_state(config)
    rng = np.random.default_rng(42)
    state.u[:, :] = rng.normal(scale=0.1, size=state.u.shape)
    state.v[:, :] = rng.normal(scale=0.1, size=state.v.shape)
    project(state, config, config.dt)
    state.validate(config)
    for array in [state.u, state.v, state.pressure, state.divergence]:
        assert np.all(np.isfinite(array))
    assert np.max(np.abs(state.u[:, 0])) <= 1e-14
    assert np.max(np.abs(state.u[:, -1])) <= 1e-14
    assert np.max(np.abs(state.v[0, :])) <= 1e-14
    assert np.max(np.abs(state.v[-1, :])) <= 1e-14
