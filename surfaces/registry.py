"""Surface type registry — name to class lookup."""

from tpms.surfaces.base import TPMSSurface
from tpms.surfaces.fks import FischerKochS
from tpms.surfaces.gyroid import Gyroid
from tpms.surfaces.iwp import IWP
from tpms.surfaces.lidinoid import Lidinoid
from tpms.surfaces.neovius import Neovius
from tpms.surfaces.schwarz_d import SchwarzD
from tpms.surfaces.schwarz_p import SchwarzP
from tpms.surfaces.split_p import SplitP

_REGISTRY: dict[str, type[TPMSSurface]] = {}


def _register(cls: type[TPMSSurface]) -> None:
    _REGISTRY[cls.name] = cls


_register(Gyroid)
_register(SchwarzP)
_register(SchwarzD)
_register(Neovius)
_register(IWP)
_register(Lidinoid)
_register(FischerKochS)
_register(SplitP)


def get_surface(name: str) -> TPMSSurface:
    """Get a surface instance by name (e.g. 'gyroid', 'schwarz-p')."""
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY.keys()))
        raise ValueError(f"Unknown surface '{name}'. Available: {available}")
    return _REGISTRY[name]()


def list_surfaces() -> list[TPMSSurface]:
    """Return instances of all registered surfaces."""
    return [cls() for cls in _REGISTRY.values()]
