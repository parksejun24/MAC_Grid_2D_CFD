import subprocess
import sys

import numpy as np


def assert_no_penetration_boundaries(state):
    assert np.allclose(state.u[:, 0], 0.0)
    assert np.allclose(state.u[:, -1], 0.0)
    assert np.allclose(state.v[0, :], 0.0)
    assert np.allclose(state.v[-1, :], 0.0)


def test_public_api_imports():
    from macfluid import SimConfig, MouseInput, make_state, render_dye, step

    config = SimConfig(nx=8, ny=8)
    state = make_state(config)
    assert render_dye(state.dye).shape == (8, 8, 3)
    assert MouseInput
    assert step


def test_timestep_loop_short_smoke():
    from macfluid import SimConfig, MouseInput, make_state, step

    config = SimConfig(nx=16, ny=16, pressure_iterations=120)
    state = make_state(config)
    mouse = MouseInput(
        pressed=True,
        position=np.array([0.5, 0.5]),
        velocity=np.array([0.5, 0.2]),
        color=np.array([0.1, 0.7, 1.0]),
    )
    for _ in range(8):
        step(state, config, config.dt, mouse)
    state.validate(config)
    for array in [state.u, state.v, state.pressure, state.divergence, state.dye]:
        assert np.all(np.isfinite(array))
    assert_no_penetration_boundaries(state)


def test_step_order_projection_after_velocity_advection():
    from macfluid import SimConfig, MouseInput, make_state, step

    config = SimConfig(nx=24, ny=24, pressure_iterations=300)
    state = make_state(config)
    mouse = MouseInput(
        pressed=True,
        position=np.array([0.5, 0.5]),
        velocity=np.array([1.0, -0.5]),
        color=np.array([1.0, 0.0, 0.0]),
    )
    info = step(state, config, config.dt, mouse)
    assert info["pre_projection_divergence"] > 0.0
    assert info["projection_after"] < info["pre_projection_divergence"]


def test_smoke_renderer_headless_output(tmp_path):
    out = tmp_path / "smoke.png"
    result = subprocess.run(
        [sys.executable, "-m", "macfluid.render", "--steps", "10", "--out", str(out)],
        check=True,
        capture_output=True,
        text=True,
        cwd=".",
    )
    assert result.returncode == 0
    assert out.exists()
    assert out.stat().st_size > 0
