"""Check that each GUI mode launches the corresponding command-line workflow."""

import pytest

from macfluid.tunnel_gui import render_arguments


def test_dye_settings_become_interactive_viewer_arguments():
    arguments = render_arguments("dye", {"dye-nx": "64", "dye-fps": "30", "dye-scale": "2"})
    assert arguments == ["dye", "--nx=64", "--scale=2", "--fps=30"]


def test_airfoil_uses_panel_and_video_resolution_settings():
    arguments = render_arguments("airfoil", {
        "naca": "2412", "chord": "0.3", "panels": "80", "sample-width": "240",
        "video-width": "1920", "video-height": "1080", "nx": "1000", "field": "speed",
        "overlay": "none",
    })
    assert arguments[0] == "airfoil"
    assert "--panels=80" in arguments
    assert "--sample-width=240" in arguments
    assert "--video-width=1920" in arguments
    assert "--video-height=1080" in arguments
    assert "--overlay=none" in arguments
    assert "--nx=1000" not in arguments


def test_custom_body_retains_grid_controls():
    arguments = render_arguments("wind-tunnel", {
        "body": "/tmp/outline.csv", "nx": "160", "ny": "80", "cfl": "0.5",
        "field": "pressure", "overlay": "flow",
    })
    assert "--body=/tmp/outline.csv" in arguments
    assert "--nx=160" in arguments
    assert "--ny=80" in arguments
    assert "--cfl=0.5" in arguments
    assert "--field=pressure" in arguments
    assert "--overlay=flow" not in arguments


def test_airfoil_requires_shape_inputs():
    with pytest.raises(ValueError, match="NACA"):
        render_arguments("airfoil", {"naca": "2412"})


def test_airfoil_smoke_overlay_reaches_cli():
    arguments = render_arguments("airfoil", {"naca": "2412", "chord": "0.3", "overlay": "smoke"})
    assert "--overlay=smoke" in arguments
