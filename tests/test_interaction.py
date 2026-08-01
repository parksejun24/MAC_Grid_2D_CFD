import numpy as np

from macfluid import (
    SimConfig,
    apply_mouse_force,
    inject_mouse_dye,
    make_state,
    screen_to_world,
    u_face_center_xy,
    v_face_center_xy,
)


def test_mouse_dye_injection_localized():
    config = SimConfig(nx=32, ny=32)
    state = make_state(config)
    pos = np.array([0.5, 0.5])
    radius = 0.08
    inject_mouse_dye(state, config, pos, np.array([1.0, 0.0, 0.0]), radius, rate=3.0, dt=0.1)
    assert state.dye[16, 16, 0] > 0.0
    for j in range(config.ny):
        for i in range(config.nx):
            x = (i + 0.5) * config.dx
            y = (j + 0.5) * config.dy
            if (x - pos[0]) ** 2 + (y - pos[1]) ** 2 > (3.0 * radius) ** 2 + 1e-15:
                assert np.max(np.abs(state.dye[j, i])) <= 1e-12
    assert np.all(np.isfinite(state.dye))


def test_mouse_force_injection_localized_and_directional():
    config = SimConfig(nx=32, ny=32)
    state = make_state(config)
    pos = np.array([0.5, 0.5])
    radius = 0.08
    apply_mouse_force(state, config, pos, np.array([2.0, -1.0]), radius, strength=4.0, dt=0.1)
    assert np.max(state.u) > 0.0
    assert np.min(state.v) < 0.0
    for j in range(config.ny):
        for i in range(config.nx + 1):
            x, y = u_face_center_xy(config, i, j)
            if (x - pos[0]) ** 2 + (y - pos[1]) ** 2 > (3.0 * radius) ** 2 + 1e-15:
                assert abs(state.u[j, i]) <= 1e-12
    for j in range(config.ny + 1):
        for i in range(config.nx):
            x, y = v_face_center_xy(config, i, j)
            if (x - pos[0]) ** 2 + (y - pos[1]) ** 2 > (3.0 * radius) ** 2 + 1e-15:
                assert abs(state.v[j, i]) <= 1e-12
    assert np.all(np.isfinite(state.u))
    assert np.all(np.isfinite(state.v))


def test_mouse_input_caps_are_respected():
    config = SimConfig(nx=16, ny=16, max_force_speed=1.0, max_dye_value=0.25)
    state = make_state(config)
    apply_mouse_force(state, config, np.array([0.5, 0.5]), np.array([1e9, 0.0]), 0.2, 10.0, 1.0)
    inject_mouse_dye(state, config, np.array([0.5, 0.5]), np.array([10.0, 10.0, 10.0]), 0.2, 10.0, 1.0)
    assert np.all(np.isfinite(state.u))
    assert np.all(np.isfinite(state.v))
    assert np.all(np.isfinite(state.dye))
    assert np.max(state.u) <= 10.0 + 1e-12
    assert np.max(state.dye) <= config.max_dye_value


def test_screen_adapter_feeds_same_world_input():
    config = SimConfig(nx=32, ny=32)
    screen_pos = (310.0, 135.0)
    world = np.array(screen_to_world(config, *screen_pos, screen_width=1000, screen_height=700))
    direct = make_state(config)
    adapted = make_state(config)
    inject_mouse_dye(direct, config, world, np.array([0.2, 0.4, 0.6]), 0.05, 2.0, 0.1)
    inject_mouse_dye(adapted, config, world, np.array([0.2, 0.4, 0.6]), 0.05, 2.0, 0.1)
    assert np.allclose(direct.dye, adapted.dye)
