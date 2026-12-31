"""Select native devices and scheduling resources for JAX."""

import jax

from ..devices import parse_device


def select_device(device: str | None, dtype: str) -> jax.Device:
    """Select one addressable device without changing global JAX settings.

    Args:
        device: Platform and optional local index.
        dtype: Required floating point precision.

    Returns:
        The selected device.
    """
    if dtype == "float64" and not jax.config.x64_enabled:
        raise ValueError("Enable jax_enable_x64 before preparing float64")
    if device is None:
        return jax.local_devices()[0]
    platform, index = parse_device(device)
    devices = jax.local_devices(backend="gpu" if platform == "cuda" else platform)
    if index is not None and index >= len(devices):
        raise ValueError(f"Unknown JAX device {device}")
    return devices[index or 0]


def configure_workers(
    device: jax.Device, num_worlds: int, num_threads: int | None
) -> tuple[None, None]:
    """Resolve the runtime's CPU concurrency.

    Args:
        device: Selected device.
        num_worlds: Number of independent worlds.
        num_threads: Requested Warp CPU worker limit.

    Returns:
        Worker count and executor, or two absent values for backend scheduling.
    """
    if num_threads is not None:
        raise ValueError("num_threads requires Warp on CPU")
    return None, None
