"""Quantitative vortex check against the original first-order advection."""

import numpy as np
import pytest

from macfluid import SimConfig, make_state, step
from macfluid.boundaries import apply_boundaries
from macfluid.pressure import project
from macfluid.sampling import sample_u_many, sample_v_many, sample_velocity_many


def _taylor_green_state(config):
    """A stationary inviscid Euler vortex with zero normal wall velocity."""
    state = make_state(config)
    u_x, u_y = np.meshgrid(
        np.arange(config.nx + 1) * config.dx,
        (np.arange(config.ny) + 0.5) * config.dy,
    )
    v_x, v_y = np.meshgrid(
        (np.arange(config.nx) + 0.5) * config.dx,
        np.arange(config.ny + 1) * config.dy,
    )
    state.u[:] = np.sin(np.pi * u_x) * np.cos(np.pi * u_y)
    state.v[:] = -np.cos(np.pi * v_x) * np.sin(np.pi * v_y)
    apply_boundaries(state, config)
    return state


def _corner_vorticity(state, config):
    return (
        (state.v[1:-1, 1:] - state.v[1:-1, :-1]) / config.dx
        - (state.u[1:, 1:-1] - state.u[:-1, 1:-1]) / config.dy
    )


def _original_velocity_step(state, config, dt):
    """Original first-order Semi-Lagrangian velocity advection and projection."""
    old_u = state.u.copy()
    old_v = state.v.copy()
    u_x, u_y = np.meshgrid(
        np.arange(config.nx + 1) * config.dx,
        (np.arange(config.ny) + 0.5) * config.dy,
    )
    v_x, v_y = np.meshgrid(
        (np.arange(config.nx) + 0.5) * config.dx,
        np.arange(config.ny + 1) * config.dy,
    )
    u_speed, v_speed = sample_velocity_many(old_u, old_v, u_x, u_y, config)
    state.u[:] = sample_u_many(
        old_u,
        np.clip(u_x - dt * u_speed, 0, config.width),
        np.clip(u_y - dt * v_speed, 0, config.height),
        config,
    )
    u_speed, v_speed = sample_velocity_many(old_u, old_v, v_x, v_y, config)
    state.v[:] = sample_v_many(
        old_v,
        np.clip(v_x - dt * u_speed, 0, config.width),
        np.clip(v_y - dt * v_speed, 0, config.height),
        config,
    )
    project(state, config, dt)


@pytest.fixture(scope="module")
def evolved_vortices():
    config = SimConfig(nx=32, ny=32, pressure_iterations=400, dye_decay=0)
    improved = _taylor_green_state(config)
    original = _taylor_green_state(config)
    initial_curl = _corner_vorticity(improved, config)
    final_info = None
    for _ in range(100):
        final_info = step(improved, config, dt=0.01)
        _original_velocity_step(original, config, dt=0.01)
    return config, improved, original, initial_curl, final_info


def test_upgraded_advection_retains_stationary_vortex_better_than_original(evolved_vortices):
    config, improved, original, initial_curl, _ = evolved_vortices
    reference_norm = np.linalg.norm(initial_curl)
    improved_curl = _corner_vorticity(improved, config)
    original_curl = _corner_vorticity(original, config)
    improved_error = np.linalg.norm(improved_curl - initial_curl) / reference_norm
    original_error = np.linalg.norm(original_curl - initial_curl) / reference_norm
    assert improved_error < 0.9 * original_error, (improved_error, original_error)


def test_upgraded_vortex_keeps_enstrophy_and_peak_bounded(evolved_vortices):
    config, improved, _, initial_curl, _ = evolved_vortices
    final_curl = _corner_vorticity(improved, config)
    enstrophy_ratio = np.sum(final_curl**2) / np.sum(initial_curl**2)
    peak_ratio = np.max(np.abs(final_curl)) / np.max(np.abs(initial_curl))
    assert 0.90 <= enstrophy_ratio <= 1.02, enstrophy_ratio
    assert 0.90 <= peak_ratio <= 1.02, peak_ratio


def test_upgraded_vortex_remains_nearly_divergence_free_after_projection(evolved_vortices):
    _, improved, _, _, info = evolved_vortices
    assert info["projection_after"] < 0.1 * info["projection_before"]
    assert np.max(np.abs(improved.u[:, [0, -1]])) < 1e-12
    assert np.max(np.abs(improved.v[[0, -1], :])) < 1e-12
