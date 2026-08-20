"""Fluid property table for thermal-hydraulic analysis.

Properties are reported at a single reference temperature; for first-cut
analysis we treat them as constants. Values from standard references
(Incropera, NIST webbook) at 1 atm, 20 C unless noted.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Fluid:
    """Single-phase fluid with constant properties.

    Units (SI):
        rho [kg/m^3], mu [Pa.s], cp [J/(kg.K)], k [W/(m.K)]
    """

    name: str
    rho: float
    mu: float
    cp: float
    k: float
    reference_temp_C: float = 20.0

    @property
    def prandtl(self) -> float:
        return self.cp * self.mu / self.k


_REGISTRY: dict[str, Fluid] = {}


def _register(fluid: Fluid) -> None:
    _REGISTRY[fluid.name] = fluid


_register(Fluid(
    name="water",
    rho=998.2, mu=1.002e-3, cp=4182.0, k=0.5984,
    reference_temp_C=20.0,
))

_register(Fluid(
    name="air",
    rho=1.204, mu=1.825e-5, cp=1006.0, k=0.02551,
    reference_temp_C=20.0,
))


def get_fluid(name: str) -> Fluid:
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY.keys()))
        raise ValueError(f"Unknown fluid '{name}'. Available: {available}")
    return _REGISTRY[name]


def list_fluids() -> list[Fluid]:
    return list(_REGISTRY.values())
