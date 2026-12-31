"""Stream identity for workspaces shared between Warp devices."""

import warp as wp


def current_stream(device: wp.Device) -> wp.Stream | None:
    """Get the stream that owns the current execution buffers.

    Args:
        device: Resolved Warp device.

    Returns:
        The active stream on CUDA or None on the CPU.
    """
    return wp.get_stream(device) if device.is_cuda else None
