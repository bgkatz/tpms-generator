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


def test_generate_unknown_surface():
    """Generating an unknown surface type should fail gracefully."""
    runner = CliRunner()
    result = runner.invoke(cli, ["generate", "nonexistent", "-o", "test.step"])
    assert result.exit_code != 0
    assert "Unknown surface" in result.output


def test_generate_help():
    """Generate --help should show all options."""
    runner = CliRunner()
    result = runner.invoke(cli, ["generate", "--help"])
    assert result.exit_code == 0
    assert "--cell-size" in result.output
    assert "--cells" in result.output
    assert "--mode" in result.output
    assert "--thickness" in result.output
    assert "--slices" in result.output
    assert "--tolerance" in result.output
