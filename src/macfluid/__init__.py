from .advection import advect_dye, advect_velocity
from .boundaries import apply_boundaries
from .config import SimConfig
from .grid import cell_center_xy, screen_to_world, u_face_center_xy, v_face_center_xy
from .interaction import MouseInput, apply_mouse_force, inject_mouse_dye
from .operators import compute_divergence
from .pressure import project, solve_pressure_jacobi
from .sampling import sample_scalar, sample_u, sample_v, sample_velocity
from .simulation import step
from .state import FluidState, make_state

__all__ = [
    "SimConfig",
    "FluidState",
    "MouseInput",
    "make_state",
    "cell_center_xy",
    "u_face_center_xy",
    "v_face_center_xy",
    "screen_to_world",
    "apply_boundaries",
    "compute_divergence",
    "solve_pressure_jacobi",
    "project",
    "sample_scalar",
    "sample_u",
    "sample_v",
    "sample_velocity",
    "advect_dye",
    "advect_velocity",
    "apply_mouse_force",
    "inject_mouse_dye",
    "step",
    "render_dye",
]


def __getattr__(name: str):
    if name == "render_dye":
        from .render import render_dye

        return render_dye
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
