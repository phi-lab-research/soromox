"""Select native devices and scheduling resources for Warp."""

from concurrent.futures import ThreadPoolExecutor

import warp as wp

from ..devices import parse_device
from .scheduling.cpu.workers import cpu_workers


def select_device(device: str | wp.Device | None, dtype: str) -> wp.Device:
    """Resolve the device for native Warp buffers.

    Args:
        device: Warp device name or default.
        dtype: Requested precision.

    Returns:
        Selected Warp device.
    """
    if isinstance(device, str):
        platform, index = parse_device(device)
        if platform == "gpu":
            device = "cuda" if index is None else f"cuda:{index}"
        elif platform == "cpu" and index == 0:
            device = "cpu"
    return wp.get_device(device)


def configure_workers(
    device: wp.Device, num_worlds: int, num_threads: int | None
) -> tuple[int | None, ThreadPoolExecutor | None]:
    """Resolve the runtime's CPU concurrency.

    Args:
        device: Selected device.
        num_worlds: Number of independent worlds.
        num_threads: Requested Warp CPU worker limit.

    Returns:
        Worker count and executor, or two absent values for backend scheduling.
    """
    if device.is_cpu:
        return cpu_workers(num_worlds, num_threads)
    if num_threads is not None:
        raise ValueError("num_threads requires Warp on CPU")
    return None, None
