"""Empirical Nu(Re,Pr) and f(Re) correlations for TPMS lattices.

The Nu coefficients for the three sheet TPMS topologies (gyroid,
Schwarz-P, Schwarz-D) come from a single unified fit published in:

    Brambati G., Guilizzoni M., Foletti S., "Convective heat transfer
    correlations for Triply Periodic Minimal Surfaces based heat
    exchangers", Applied Thermal Engineering 242 (2024) 122492.
    DOI: 10.1016/j.applthermaleng.2024.122492

    Nu = 0.0964 * Re^0.7136 * Pr^0.4,  validated 5000 <= Re <= 50000,
    0.7 <= Pr <= 7, 70% <= porosity <= 90%, +/- 20% scatter band.

CONVENTION MISMATCH FLAG. Brambati's paper uses *interstitial*
velocity at the maximum-pore-area cross-section and the *pore
diameter* d_p (largest inscribed sphere) as the Re length scale, but
Nu uses the hydraulic diameter D_h = 4 V_fluid / A_wetted. This
codebase uses superficial velocity and D_h for BOTH Re and Nu.
Applying Brambati's coefficients here is a deliberate approximation
that holds the Nu-side scaling and the exponents but shifts the Re
scale by an O(1)-O(few) factor (geometry-dependent). For order-of-
magnitude work this is acceptable; for absolute accuracy, compute
d_p per surface and switch the Re convention to match Brambati.

The friction-factor coefficients are NOT from Brambati (the paper
does not publish a friction factor). They are an order-of-magnitude
placeholder of the form f = A/Re + B with A ~ Hagen-Poiseuille
parallel-plate constant and B ~ literature-typical Forchheimer
plateau. Replace these with values from a friction-specific source
(Renon & Jeanningros 2024, IJHMT, S0017931024014273; Kaur & Singh
2021, Numer. Heat Transfer A 79(8)) before trusting absolute dP.

Conventions enforced across the registry:
  - Re = rho * u_s * D_h / mu, with u_s = SUPERFICIAL velocity.
  - D_h = 4 * eps / sigma (porous-media hydraulic diameter).
  - Sheet topology (zero level set thickened symmetrically).
  - Nu = h * D_h / k_f.
  - f = dP * D_h / (0.5 * rho * u_s^2 * L) (Darcy friction factor).
"""

import warnings
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Correlation:
    """Nu and f correlations for one (surface, topology) combination.

    Attributes
    ----------
    surface : str
        Surface name (matches `tpms.surfaces.registry`).
    topology : str
        "sheet" or "solid". Only "sheet" is wired up today.
    nu_fn : Callable[[float, float], float]
        Nu = nu_fn(Re, Pr).
    f_fn : Callable[[float], float]
        f  = f_fn(Re).
    re_range : tuple[float, float]
        Validity band for Re; out-of-range calls trigger a warning.
    pr_range : tuple[float, float]
        Validity band for Pr.
    source : str
        Citation tag for the underlying paper.
    notes : str
        Caveats: provisional status, sheet/solid distinction, etc.
    nu_floor : float
        Lower bound on Nu, applied in `evaluate()`. Represents the
        laminar conduction-limited asymptote that any pure-Re power-law
        correlation under-predicts at Re -> 0. Default 3.66 is the
        isothermal-wall, fully-developed, round-pipe value (Hagen-
        Poiseuille flow); set to 0 to disable.
    """

    surface: str
    topology: str
    nu_fn: Callable[[float, float], float]
    f_fn: Callable[[float], float]
    re_range: tuple[float, float]
    pr_range: tuple[float, float]
    source: str
    notes: str = ""
    nu_floor: float = 3.66


_REGISTRY: dict[tuple[str, str], Correlation] = {}


def _register(c: Correlation) -> None:
    _REGISTRY[(c.surface, c.topology)] = c


# ---------------------------------------------------------------------------
# Brambati 2024 unified Nu correlation: Nu = 0.0964 * Re^0.7136 * Pr^0.4,
# applied to all three sheet topologies (gyroid, Schwarz-P, Schwarz-D)
# per the paper's validation. Friction factor: see module-level note —
# placeholder, NOT from Brambati.
# ---------------------------------------------------------------------------

_BRAMBATI_RE_RANGE = (5000.0, 50000.0)
_BRAMBATI_PR_RANGE = (0.7, 7.0)
_BRAMBATI_SOURCE = (
    "Brambati, Guilizzoni & Foletti, Appl. Therm. Eng. 242, 122492 (2024). "
    "Nu = 0.0964 Re^0.7136 Pr^0.4, sheet TPMS, +/-20% scatter."
)
_CONVENTION_NOTE = (
    "Re uses superficial velocity and D_h here; Brambati uses pore-diameter "
    "Re with interstitial velocity. Exponents and Nu-side scaling preserved; "
    "absolute Re differs by an O(1)-O(few) geometry-dependent factor."
)
_FRICTION_NOTE = (
    "Friction factor is a placeholder f = 96/Re + 0.45 (Hagen-Poiseuille "
    "parallel-plate analog + literature-typical Forchheimer plateau), NOT "
    "from Brambati. Replace with a verified source for absolute dP."
)


def _nu_brambati(re: float, pr: float) -> float:
    return 0.0964 * re ** 0.7136 * pr ** 0.4


def _f_placeholder(re: float) -> float:
    return 96.0 / re + 0.45


_register(Correlation(
    surface="gyroid",
    topology="sheet",
    nu_fn=_nu_brambati,
    f_fn=_f_placeholder,
    re_range=_BRAMBATI_RE_RANGE,
    pr_range=_BRAMBATI_PR_RANGE,
    source=_BRAMBATI_SOURCE,
    notes=f"Sheet-topology gyroid. {_CONVENTION_NOTE} {_FRICTION_NOTE}",
))

_register(Correlation(
    surface="schwarz-p",
    topology="sheet",
    nu_fn=_nu_brambati,
    f_fn=_f_placeholder,
    re_range=_BRAMBATI_RE_RANGE,
    pr_range=_BRAMBATI_PR_RANGE,
    source=_BRAMBATI_SOURCE,
    notes=(
        f"Sheet-topology Schwarz-P; same Brambati fit as gyroid (paper "
        f"validates the single correlation across all three sheet topologies). "
        f"{_CONVENTION_NOTE} {_FRICTION_NOTE}"
    ),
))

_register(Correlation(
    surface="schwarz-d",
    topology="sheet",
    nu_fn=_nu_brambati,
    f_fn=_f_placeholder,
    re_range=_BRAMBATI_RE_RANGE,
    pr_range=_BRAMBATI_PR_RANGE,
    source=_BRAMBATI_SOURCE,
    notes=(
        f"Sheet-topology Schwarz-D; same Brambati fit as gyroid. "
        f"{_CONVENTION_NOTE} {_FRICTION_NOTE}"
    ),
))


# Default fallback for surfaces with no published correlation.
def _nu_default(re: float, pr: float) -> float:
    return _nu_brambati(re, pr)


def _f_default(re: float) -> float:
    return _f_placeholder(re)


def get_correlation(surface: str, topology: str = "sheet") -> Correlation:
    """Look up the Nu/f correlation for a surface.

    Falls back to the gyroid correlation with a warning for surfaces
    that have no entry yet.
    """
    key = (surface, topology)
    if key in _REGISTRY:
        return _REGISTRY[key]

    warnings.warn(
        f"No correlation registered for ({surface!r}, {topology!r}); "
        f"falling back to gyroid-sheet. Results are unreliable for "
        f"non-gyroid surfaces until a real fit is added.",
        UserWarning,
        stacklevel=2,
    )
    return Correlation(
        surface=surface,
        topology=topology,
        nu_fn=_nu_default,
        f_fn=_f_default,
        re_range=_BRAMBATI_RE_RANGE,
        pr_range=_BRAMBATI_PR_RANGE,
        source=f"FALLBACK: Brambati 2024 gyroid (no correlation for {surface}/{topology})",
        notes=(
            f"Brambati Nu fit applied to {surface}/{topology} which has no "
            f"published correlation in the registry. {_CONVENTION_NOTE} "
            f"{_FRICTION_NOTE}"
        ),
    )


def list_correlations() -> list[Correlation]:
    return list(_REGISTRY.values())


def evaluate(c: Correlation, re: float, pr: float) -> tuple[float, float]:
    """Return (Nu, f) and warn if (Re, Pr) lie outside the validity band.

    Nu is clamped from below by `c.nu_floor` (default 3.66, the laminar
    conduction-limited asymptote). At very low Re, a pure power-law fit
    like Brambati's `Nu = a Re^0.71 Pr^0.4` undershoots the physical
    floor; the clamp prevents h from collapsing to nonsense values when
    callers extrapolate into the laminar regime.
    """
    re_min, re_max = c.re_range
    pr_min, pr_max = c.pr_range

    if not (re_min <= re <= re_max):
        warnings.warn(
            f"Re={re:.1f} is outside validity band [{re_min}, {re_max}] "
            f"for {c.surface}/{c.topology}. Extrapolating.",
            UserWarning,
            stacklevel=2,
        )
    if not (pr_min <= pr <= pr_max):
        warnings.warn(
            f"Pr={pr:.2f} is outside validity band [{pr_min}, {pr_max}] "
            f"for {c.surface}/{c.topology}. Extrapolating.",
            UserWarning,
            stacklevel=2,
        )

    nu = max(c.nu_fn(re, pr), c.nu_floor)
    return nu, c.f_fn(re)
