"""Select an explicitly requested optional execution package."""

from importlib import import_module
from importlib.util import find_spec
from types import ModuleType


def load_backend(name: str) -> ModuleType:
    """Load only the selected dependency and its operand implementation.

    Args:
        name: Explicit backend name, jax or warp.

    Returns:
        Backend module responsible for device selection and binding.

    Raises:
        ImportError: If the requested extra is unavailable.
        ValueError: If the backend is unknown.
    """
    if name not in ("jax", "warp"):
        raise ValueError("Choose backend='jax' or backend='warp'")
    if find_spec(name) is None:
        raise ImportError(f"Install soromox[{name}] to use {name}")
    return import_module(f"{__package__}.{name}.operands")
