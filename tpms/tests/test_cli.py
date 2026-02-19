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


def test_generate_tube_help():
    """generate-tube --help should show all options."""
    runner = CliRunner()
    result = runner.invoke(cli, ["generate-tube", "--help"])
    assert result.exit_code == 0
    assert "--circumference" in result.output
    assert "--wall" in result.output
    assert "--length" in result.output
    assert "--grid-res" in result.output
