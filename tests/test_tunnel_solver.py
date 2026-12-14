import numpy as np
import pytest

from macfluid import SimConfig
from macfluid.tunnel_solver import TunnelSolver


def _config():
    return SimConfig(nx=64, ny=32, width=2.0, height=1.0, pressure_iterations=500)


def _square():
    return np.array([[0.7, 0.4], [0.9, 0.4], [0.9, 0.6], [0.7, 0.6]])


def test_empty_tunnel_preserves_uniform_flow_and_flux():
    solver = TunnelSolver(_config(), speed=0.5)
    for _ in range(5):
        info = solver.step(0.01)
    np.testing.assert_allclose(solver.state.u, 0.5)
    np.testing.assert_allclose(solver.state.v, 0.0)
    assert info['projection_after'] == 0.0
    assert info['inlet_flux'] == info['outlet_flux'] == 0.5


def test_solid_blocks_flux_and_pressure_reduces_divergence():
    solver = TunnelSolver(_config(), speed=0.5, polygon=_square())
    assert solver.solid.sum() > 0
    info = solver.step(0.01)
    u_mask, v_mask = solver._face_masks()
    assert np.max(np.abs(solver.state.u[:, 1:-1][u_mask])) == 0.0
    assert np.max(np.abs(solver.state.v[1:-1, :][v_mask])) == 0.0
    assert info['projection_after'] < 0.02 * info['projection_before']
    assert np.all(np.isfinite(solver.state.pressure))
    assert np.all(np.isfinite(solver.state.u))
    assert np.all(np.isfinite(solver.state.v))
    for _ in range(4):
        info = solver.step(0.01)
    assert abs(info['inlet_flux'] - info['outlet_flux']) < 0.05


def test_rotation_moves_mask_and_applies_moving_wall_velocity():
    solver = TunnelSolver(_config(), speed=0.5, polygon=_square(), pivot=(0.8, 0.5))
    before = solver.solid.copy()
    solver.set_pose(30.0, angular_velocity=20.0)
    assert not np.array_equal(before, solver.solid)
    u_mask, v_mask = solver._face_masks()
    assert np.any(np.abs(solver.state.u[:, 1:-1][u_mask]) > 0.0)
    assert np.any(np.abs(solver.state.v[1:-1, :][v_mask]) > 0.0)
    info = solver.step(min(0.005, solver.safe_dt(angular_velocity=20.0)),
                       angle=30.0, angular_velocity=20.0)
    assert np.isfinite(info['projection_after'])
    assert info['projection_after'] < 0.05 * info['projection_before']


def test_bad_inputs_fail_before_producing_results():
    config = _config()
    with pytest.raises(ValueError, match='speed'):
        TunnelSolver(config, speed=-1)
    with pytest.raises(ValueError, match='grid resolution'):
        TunnelSolver(config, speed=0.5, polygon=np.array([[.5, .5], [.51, .5], [.5, .51]]))
    solver = TunnelSolver(config, speed=.5, polygon=_square(), pivot=(0.1, 0.5))
    with pytest.raises(ValueError, match='CFL'):
        solver.step(1.0)
    with pytest.raises(ValueError, match='remain inside'):
        solver.set_pose(180.0)
