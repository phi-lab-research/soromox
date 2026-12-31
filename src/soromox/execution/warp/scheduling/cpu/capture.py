"""Record native Warp CPU graphs for repeated launches on stable buffers."""

from collections.abc import Callable
from functools import partial

import warp as wp

from .. import run_sequence


def can_capture_cpu(device: wp.Device) -> bool:
    """Check whether private CPU replay is available.

    Args:
        device: Device that owns the rollout.

    Returns:
        True on the CPU outside an enclosing tape or graph recording.
    """
    return device.is_cpu and device.runtime.tape is None and not device.is_capturing


def capture_step(commands: list[Callable[[], None]]) -> Callable[[], None]:
    """Record one direction of an alternating buffer pair on the caller thread.

    Args:
        commands: Prepared launches whose inputs are owned by the sequence.

    Returns:
        A single replay command retaining the native CPU graph.
    """
    with wp.ScopedCapture(device="cpu", apic=True, force_module_load=False) as capture:
        run_sequence(commands)
    return partial(wp.capture_launch, capture.graph)
