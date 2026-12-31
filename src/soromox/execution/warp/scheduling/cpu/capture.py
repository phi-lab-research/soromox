"""Record native Warp CPU graphs for repeated launches on stable buffers."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from threading import Condition

import warp as wp

from .. import run_sequence

# Warp owns one CPU recorder per process. Protect the complete submission,
# including copies before and after replay, across independent host threads.
_condition = Condition()
_active_rollouts = 0
_waiting_recorders = 0


@contextmanager
def cpu_rollout(*, record: bool) -> Iterator[None]:
    """Exclude CPU graph recording while allowing independent warm rollouts.

    Args:
        record: Whether this caller may need to record a new graph.

    Returns:
        A scope covering submission and completion of all worker commands.
    """
    global _active_rollouts, _waiting_recorders
    with _condition:
        if record:
            _waiting_recorders += 1
            try:
                _condition.wait_for(lambda: _active_rollouts == 0)
                yield
            finally:
                _waiting_recorders -= 1
                _condition.notify_all()
            return
        _condition.wait_for(lambda: _waiting_recorders == 0)
        _active_rollouts += 1
    try:
        yield
    finally:
        with _condition:
            _active_rollouts -= 1
            if not _active_rollouts:
                _condition.notify_all()


def can_capture_cpu(device: wp.Device) -> bool:
    """Check whether private CPU replay is available.

    Args:
        device: Device that owns the rollout.

    Returns:
        True on the CPU outside an enclosing tape or graph recording.
    """
    return device.is_cpu and device.runtime.tape is None and not device.is_capturing


def capture_step(commands: list[Callable[[], None]]) -> Callable[[], None]:
    """Record a private rollout step on the caller thread.

    Args:
        commands: Prepared launches whose inputs are owned by the sequence.

    Returns:
        A single replay command retaining the native CPU graph.
    """
    with wp.ScopedCapture(device="cpu", apic=True, force_module_load=False) as capture:
        run_sequence(commands)
    return partial(wp.capture_launch, capture.graph)
