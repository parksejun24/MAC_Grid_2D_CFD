import numpy as np

from macfluid import SimConfig, sample_scalar, sample_u, sample_v, sample_velocity


def test_scalar_bilinear_linear_field_exact():
    config = SimConfig(nx=16, ny=16)
    field = np.zeros((config.ny, config.nx))
    for j in range(config.ny):
        for i in range(config.nx):
            x = (i + 0.5) * config.dx
            y = (j + 0.5) * config.dy
            field[j, i] = 2.0 * x - 3.0 * y + 0.25
    x, y = 0.37, 0.61
    assert abs(float(sample_scalar(field, x, y, config)) - (2.0 * x - 3.0 * y + 0.25)) <= 1e-12


def test_rgb_bilinear_preserves_channels():
    config = SimConfig(nx=16, ny=16)
    field = np.zeros((config.ny, config.nx, 3))
    for j in range(config.ny):
        for i in range(config.nx):
            x = (i + 0.5) * config.dx
            y = (j + 0.5) * config.dy
            field[j, i] = np.array([x + 2.0 * y, 3.0 * x - y, -x + 0.5 * y])
    x, y = 0.43, 0.58
    expected = np.array([x + 2.0 * y, 3.0 * x - y, -x + 0.5 * y])
    actual = sample_scalar(field, x, y, config)
    assert actual.shape == (3,)
    assert np.allclose(actual, expected, atol=1e-12)


def test_mac_sample_u_v_offsets():
    config = SimConfig(nx=16, ny=16)
    u = np.zeros((config.ny, config.nx + 1))
    v = np.zeros((config.ny + 1, config.nx))
    for j in range(config.ny):
        for i in range(config.nx + 1):
            x = i * config.dx
            y = (j + 0.5) * config.dy
            u[j, i] = 4.0 * x - 1.5 * y + 0.2
    for j in range(config.ny + 1):
        for i in range(config.nx):
            x = (i + 0.5) * config.dx
            y = j * config.dy
            v[j, i] = -2.0 * x + 5.0 * y - 0.1
    x, y = 0.36, 0.52
    assert abs(sample_u(u, x, y, config) - (4.0 * x - 1.5 * y + 0.2)) <= 1e-12
    assert abs(sample_v(v, x, y, config) - (-2.0 * x + 5.0 * y - 0.1)) <= 1e-12
    assert np.allclose(
        sample_velocity(u, v, x, y, config),
        [4.0 * x - 1.5 * y + 0.2, -2.0 * x + 5.0 * y - 0.1],
        atol=1e-12,
    )


def test_sampling_edges_no_out_of_bounds():
    config = SimConfig(nx=8, ny=8)
    field = np.arange(config.ny * config.nx, dtype=np.float64).reshape(config.ny, config.nx)
    assert np.isfinite(sample_scalar(field, 0.0, 0.0, config))
    assert np.isfinite(sample_scalar(field, config.width, config.height, config))
    assert sample_scalar(field, -1e-6, -1e-6, config) == field[0, 0]
    assert sample_scalar(field, config.width + 1e-6, config.height + 1e-6, config) == field[-1, -1]
