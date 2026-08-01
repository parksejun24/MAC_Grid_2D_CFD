import numpy as np

from macfluid import (
    SimConfig,
    cell_center_xy,
    make_state,
    screen_to_world,
    u_face_center_xy,
    v_face_center_xy,
)


def test_default_grid_shapes():
    config = SimConfig(nx=16, ny=16)
    state = make_state(config)
    assert state.pressure.shape == (16, 16)
    assert state.divergence.shape == (16, 16)
    assert state.dye.shape == (16, 16, 3)
    assert state.u.shape == (16, 17)
    assert state.v.shape == (17, 16)
    state.validate(config)


def test_coordinate_helpers_row_major_contract():
    config = SimConfig(nx=16, ny=16)
    i, j = 3, 5
    assert np.allclose(cell_center_xy(config, i, j), ((i + 0.5) * config.dx, (j + 0.5) * config.dy), atol=1e-12)
    assert np.allclose(u_face_center_xy(config, i, j), (i * config.dx, (j + 0.5) * config.dy), atol=1e-12)
    assert np.allclose(v_face_center_xy(config, i, j), ((i + 0.5) * config.dx, j * config.dy), atol=1e-12)


def test_screen_to_world_y_inversion_and_clamp():
    config = SimConfig(nx=20, ny=20)
    assert screen_to_world(config, 0, 0, 800, 600) == (0.0, config.height)
    assert screen_to_world(config, 800, 600, 800, 600) == (config.width, 0.0)
    assert np.allclose(screen_to_world(config, 200, 450, 800, 600), (0.25, 0.25), atol=1e-12)
    assert screen_to_world(config, -5, 605, 800, 600) == (0.0, 0.0)
