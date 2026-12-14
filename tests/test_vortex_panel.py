import numpy as np
import pytest

from macfluid.airfoils import naca_polygon
from macfluid.tunnel_render import panel_flow_image
from macfluid.vortex_panel import VortexPanelSolver


def test_rotating_surface_and_shed_wake_satisfy_current_pose():
    chord, speed = 0.3, 11.0
    pivot = (0.25 * chord, 0.0)
    solver = VortexPanelSolver(naca_polygon("2412", chord), pivot, chord, speed, panels=40)
    previous = solver.step(0.0, angle=-8.0, angular_velocity=0.0)
    rate = 35.0
    for i in range(1, 16):
        current = solver.step(0.006, angle=-8.0 + i * 0.006 * rate, angular_velocity=rate)
        assert current["new_wake_circulation"] == pytest.approx(
            previous["bound_circulation"] - current["bound_circulation"], abs=1e-12
        )
        previous = current

    arm = solver.centers - pivot
    surface_velocity = np.deg2rad(rate) * np.column_stack((arm[:, 1], -arm[:, 0]))
    relative_normal = np.sum((solver.velocity(solver.centers) - surface_velocity) * solver.normal, axis=1)
    assert np.max(np.abs(relative_normal)) < 1e-7
    assert abs(current["total_circulation"]) < 1e-12
    assert abs(current["kutta_residual"]) < 1e-10
    assert solver.wake_positions[0, 0] > solver.wake_positions[-1, 0]


def test_symmetric_airfoil_at_zero_incidence_has_no_starting_circulation():
    solver = VortexPanelSolver(naca_polygon("0012", 1.0), (0.25, 0.0), 1.0, 2.0, panels=40)
    state = solver.step(0.0, angle=0.0, angular_velocity=0.0)
    assert state["bound_circulation"] == pytest.approx(0.0, abs=1e-11)
    assert state["new_wake_circulation"] == pytest.approx(0.0, abs=1e-11)


@pytest.mark.parametrize("field", ["speed", "vorticity"])
def test_flow_overlay_adds_lines_and_wake_without_painting_over_airfoil(field):
    solver = VortexPanelSolver(naca_polygon("2412", 0.3) + [1.0, 0.75], (1.075, 0.75), 0.3, 2.0)
    solver.step(0.0, angle=12.0, angular_velocity=0.0)
    solver.step(0.02, angle=12.0, angular_velocity=0.0)
    args = (solver, 3.0, 1.5, field, 4.0, 320, 160, 80)
    base = panel_flow_image(*args, overlay=False)
    overlay = panel_flow_image(*args)
    body = np.all(base == [26, 29, 37], axis=-1)
    assert np.any(body)
    np.testing.assert_array_equal(base[body], overlay[body])
    assert np.count_nonzero(np.any(base != overlay, axis=-1)) > 320
    assert np.any(np.all(overlay == [251, 111, 46], axis=-1))
