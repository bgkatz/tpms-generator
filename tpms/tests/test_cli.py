"""Tests for the CLI interface."""

import pytest
from click.testing import CliRunner

from tpms.cli import cli


def test_list_surfaces():
    """list-surfaces command should show all surface types."""
    runner = CliRunner()
    result = runner.invoke(cli, ["list-surfaces"])
    assert result.exit_code == 0
    assert "gyroid" in result.output
    assert "schwarz-p" in result.output
    assert "neovius" in result.output


def test_generate_mesh_help():
    """generate-mesh --help should show all options."""
    runner = CliRunner()
    result = runner.invoke(cli, ["generate-mesh", "--help"])
    assert result.exit_code == 0
    assert "--grid-res" in result.output
    assert "--cell-size" in result.output
    assert "--cells" in result.output
    assert "--thickness" in result.output


def test_generate_surface_help():
    """generate-surface --help should show all options."""
    runner = CliRunner()
    result = runner.invoke(cli, ["generate-surface", "--help"])
    assert result.exit_code == 0
    assert "--layout-res" in result.output
    assert "--samples" in result.output
    assert "--cell-size" in result.output
    assert "--preview-obj" in result.output


def test_generate_surface_writes_step(tmp_path):
    """generate-surface should produce a STEP file end to end."""
    runner = CliRunner()
    out = tmp_path / "cell.step"
    result = runner.invoke(cli, [
        "generate-surface", "gyroid", "-o", str(out),
        "--layout-res", "6", "--samples", "5",
    ])
    assert result.exit_code == 0, result.output
    assert "patches" in result.output
    text = out.read_text()
    assert text.startswith("ISO-10303-21;")
    assert "ADVANCED_FACE" in text


def test_generate_surface_tube_help():
    """generate-surface-tube --help should show all options."""
    runner = CliRunner()
    result = runner.invoke(cli, ["generate-surface-tube", "--help"])
    assert result.exit_code == 0
    assert "--circumference" in result.output
    assert "--wall" in result.output
    assert "--length" in result.output
    assert "--layout-res" in result.output
    assert "--samples" in result.output


def test_generate_surface_tube_writes_step(tmp_path):
    """generate-surface-tube should produce a STEP file end to end."""
    runner = CliRunner()
    out = tmp_path / "tube.step"
    result = runner.invoke(cli, [
        "generate-surface-tube", "gyroid", "-o", str(out),
        "--circumference", "3", "--layout-res", "6", "--samples", "5",
    ])
    assert result.exit_code == 0, result.output
    assert "Inner radius" in result.output
    text = out.read_text()
    assert text.startswith("ISO-10303-21;")
    assert "ADVANCED_FACE" in text


def test_generate_surface_solid_writes_step(tmp_path):
    """generate-surface --thickness should produce a STEP solid."""
    runner = CliRunner()
    out = tmp_path / "solid.step"
    result = runner.invoke(cli, [
        "generate-surface", "gyroid", "-o", str(out),
        "--layout-res", "6", "--samples", "5", "--thickness", "1.0",
    ])
    assert result.exit_code == 0, result.output
    assert "solid" in result.output
    text = out.read_text()
    assert "MANIFOLD_SOLID_BREP" in text
    assert "CLOSED_SHELL" in text


def test_generate_surface_unknown_surface():
    runner = CliRunner()
    result = runner.invoke(cli, ["generate-surface", "nope", "-o", "x.step"])
    assert result.exit_code == 1


def test_generate_tube_help():
    """generate-tube --help should show all options."""
    runner = CliRunner()
    result = runner.invoke(cli, ["generate-tube", "--help"])
    assert result.exit_code == 0
    assert "--circumference" in result.output
    assert "--wall" in result.output
    assert "--length" in result.output
    assert "--grid-res" in result.output
