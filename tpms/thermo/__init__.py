"""Thermal-hydraulic analysis of TPMS lattices.

Computes pressure drop and outlet fluid temperature for a fluid flowing
through a TPMS lattice with isothermal solid walls. Empirical Nu and f
correlations live in `correlations.py` and should be treated as
provisional until verified against the cited papers.
"""

from tpms.thermo.analysis import ThermalResult, analyze_flat, analyze_tube
from tpms.thermo.correlations import (
    Correlation,
    get_correlation,
    list_correlations,
)
from tpms.thermo.fluids import Fluid, get_fluid, list_fluids
from tpms.thermo.geometry import (
    GeometryResult,
    compute_geometry,
    compute_tube_geometry,
)

__all__ = [
    "GeometryResult",
    "compute_geometry",
    "compute_tube_geometry",
    "Fluid",
    "get_fluid",
    "list_fluids",
    "Correlation",
    "get_correlation",
    "list_correlations",
    "ThermalResult",
    "analyze_flat",
    "analyze_tube",
]
