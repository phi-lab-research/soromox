"""Warp device and operand bindings."""

import warp as wp


def select_device(device: str | None, dtype: str) -> object:
    """Resolve the device for native Warp buffers.

    Args:
        device: Warp device name or default.
        dtype: Requested precision.

    Returns:
        Selected Warp device.
    """
    return wp.get_device(device)


def unsupported(model: object, name: str) -> str:
    """Report operations awaiting a backend implementation.

    Args:
        model: Built mechanism.
        name: Requested operation.

    Returns:
        Reason the operation cannot be bound.
    """
    return "operation unavailable"
