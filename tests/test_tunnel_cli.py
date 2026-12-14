import csv
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest
from macfluid import tunnel
from macfluid.__main__ import main


def invoke(mode, output, *args):
    return subprocess.run(
        [sys.executable, "-m", "macfluid", mode, "--output", str(output),
         "--nx", "64", "--ny", "32", "--duration", "1", "--fps", "3",
         "--simulation-time", "0.06", "--warmup", "0", "--video-width", "192",
         "--video-height", "96", "--pressure-iterations", "100", *args],
        capture_output=True, text=True,
    )


def telemetry(output):
    with (output / "telemetry.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_custom_outline_renders_png_and_records_configured_inlet_flux(tmp_path):
    body = tmp_path / "body.csv"
    body.write_text("x,y\n2,2\n3,2\n3,3\n2,3\n")
    output = tmp_path / "tunnel"
    result = invoke("wind-tunnel", output, "--body", str(body), "--speed", "1.7", "--format", "png")
    assert result.returncode == 0, result.stderr
    data = telemetry(output)
    assert len(data) == 3
    assert all(float(row["inlet_flux"]) == pytest.approx(8.5) for row in data)
    assert all(int(row["solid_cells"]) > 0 for row in data)
    assert len(list((output / "frames").glob("*.png"))) == 3
    assert struct.unpack(">II", (output / "final.png").read_bytes()[16:24]) == (192, 96)
    settings = json.loads((output / "settings.json").read_text())
    assert settings["recorded_time_s"] == pytest.approx(0.06)
    assert settings["playback_time_s"] == pytest.approx(1.0)


@pytest.mark.parametrize("naca", ["2412", "23012", "63-412", "65-018"])
def test_airfoil_sweep_records_both_endpoints_and_geometry(tmp_path, naca):
    output = tmp_path / "airfoil"
    result = invoke(
        "airfoil", output, "--naca", naca, "--chord", "1", "--format", "png",
        "--solver", "mac",
        "--nx", "96", "--ny", "48", "--length", "6",
        "--aoa-start", "-6", "--aoa-end", "18", "--field", "pressure",
    )
    assert result.returncode == 0, result.stderr
    data = telemetry(output)
    assert [float(row["aoa_deg"]) for row in data] == pytest.approx([-6, 6, 18])
    assert all(int(row["solid_cells"]) > 0 for row in data)
    assert (output / "body.csv").is_file()
    assert (output / "frames/000000.png").read_bytes() != (output / "frames/000002.png").read_bytes()


@pytest.mark.parametrize("naca", ["2412", "23012", "63-412", "67-015"])
def test_default_airfoil_panels_conserve_circulation_and_render_selected_resolution(tmp_path, naca):
    output = tmp_path / "panels"
    assert main([
        "airfoil", "--output", str(output), "--naca", naca, "--chord", "0.3",
        "--aoa-start", "-4", "--aoa-end", "8", "--format", "png",
        "--duration", "1", "--fps", "3", "--simulation-time", "0.12",
        "--warmup", "0.04", "--video-width", "199", "--video-height", "113",
        "--panels", "24", "--sample-width", "40", "--field", "vorticity",
    ]) == 0
    rows = telemetry(output)
    assert [float(row["aoa_deg"]) for row in rows] == pytest.approx([-4, 2, 8])
    assert max(abs(float(row["total_circulation"])) for row in rows) < 1e-10
    assert max(float(row["boundary_normal_residual"]) for row in rows) < 1e-10
    assert max(abs(float(row["kutta_residual"])) for row in rows) < 1e-10
    assert float(rows[-1]["wake_vortices"]) > float(rows[0]["wake_vortices"])
    assert "inlet_flux" not in rows[0]
    assert struct.unpack(">II", (output / "final.png").read_bytes()[16:24]) == (199, 113)
    assert (output / "frames/000000.png").read_bytes() != (output / "final.png").read_bytes()
    settings = json.loads((output / "settings.json").read_text())
    assert settings["solver"] == "panel"
    assert settings["overlay"] == "smoke"
    assert settings["panels"] == 24 and settings["nx"] is None
    assert len((output / "wake.csv").read_text().splitlines()) > 2


def test_invalid_geometry_does_not_publish_a_run(tmp_path):
    body = tmp_path / "body.csv"
    body.write_text("x,y\n-1,1\n0,2\n1,1\n")
    output = tmp_path / "invalid"
    result = invoke("wind-tunnel", output, "--body", str(body), "--format", "png")
    assert result.returncode != 0
    assert "clearance" in result.stderr
    assert not output.exists()


def test_default_output_goes_to_downloads_and_reports_progress(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    result = main([
        "wind-tunnel", "--nx", "16", "--ny", "8", "--fps", "4", "--duration", "0.5",
        "--warmup", "0.02", "--simulation-time", "0.02", "--video-width", "32",
        "--video-height", "16", "--format", "png",
    ])
    assert result == 0
    logs = capsys.readouterr()
    output = Path(logs.out.strip())
    assert output.parent == tmp_path / "Downloads"
    assert output.name.startswith("macfluid-wind-tunnel-")
    assert (output / "final.png").is_file()
    assert json.loads((output / "settings.json").read_text())["output"] == str(output)
    assert "0%  Warming up" in logs.err
    assert "Simulating frame 2/2" in logs.err
    assert "99%  Saving PNG results" in logs.err
    assert "100%  Saved" in logs.err


def test_progress_reports_steps_within_the_first_percent(monkeypatch, capsys):
    timestamps = iter([0.0, 3.0, 6.0])
    monkeypatch.setattr(tunnel, "monotonic", lambda: next(timestamps))
    with tunnel._RenderProgress() as progress:
        progress.update(0.0, "Warming up", force=True)
        progress.update(0.000012, "Warming up · step 1")
        progress.update(0.000024, "Warming up · step 2")

    logs = capsys.readouterr().err
    assert "0.001%  Warming up · step 1" in logs
    assert "0.002%  Warming up · step 2" in logs


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required for MP4")
def test_ffmpeg_can_decode_the_rendered_video(tmp_path):
    output = tmp_path / "movie"
    result = invoke("wind-tunnel", output)
    assert result.returncode == 0, result.stderr
    assert "99%  Finalizing MP4" in result.stderr
    assert "100%  Saved" in result.stderr
    decode = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(output / "flow.mp4"), "-f", "null", "-"],
        capture_output=True, text=True,
    )
    assert decode.returncode == 0, decode.stderr
    assert len(telemetry(output)) == 3
