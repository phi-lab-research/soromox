"""JAX device and operand bindings."""

import jax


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
    platform, _, index = device.partition(":")
    devices = jax.local_devices(backend="gpu" if platform == "cuda" else platform)
    if index and (not index.isdigit() or int(index) >= len(devices)):
        raise ValueError(f"Unknown JAX device {device}")
    return devices[int(index or 0)]


def unsupported(model: object, name: str) -> str:
    """Report operations awaiting a backend implementation.

    Args:
        model: Built mechanism.
        name: Requested operation.

    Returns:
        Reason the operation cannot be bound.
    """
    return "operation unavailable"
