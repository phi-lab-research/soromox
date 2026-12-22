"""SoRoMoX public API. Load numerical implementations on first use."""

from importlib.metadata import version
from typing import TYPE_CHECKING

from . import actuation, autodiff, simulation, systems, utils
from . import execution as execution
from ._lazy import lazy_exports

if TYPE_CHECKING:
    from .actuation import *  # noqa: F403
    from .autodiff import *  # noqa: F403
    from .execution import ExecutionBackend as ExecutionBackend
    from .execution import GVSBackendParams as GVSBackendParams
    from .execution import InertiaSolver as InertiaSolver
    from .execution import PCSBackendParams as PCSBackendParams
    from .simulation import *  # noqa: F403
    from .systems import *  # noqa: F403
    from .utils import *  # noqa: F403

__version__ = version("soromox")

__all__, __getattr__, __dir__ = lazy_exports(
    __name__,
    {
        ".systems": systems.__all__,
        ".simulation": simulation.__all__,
        ".execution": (
            "ExecutionBackend",
            "InertiaSolver",
            "GVSBackendParams",
            "PCSBackendParams",
        ),
        ".actuation": actuation.__all__,
        ".utils": utils.__all__,
        ".autodiff": autodiff.__all__,
    },
)
