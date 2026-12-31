"""Native Warp device selection."""

from unittest.mock import patch

import pytest
import warp as wp

from soromox.execution.warp.devices import select_device
from soromox.execution.warp.scheduling.cpu import workers
from tests.execution.integration_cases import rotor


def test_device_aliases(device: str) -> None:
    """Resolve the common selector and an already selected Warp device.

    Args:
        device: CPU or first CUDA device.
    """
    expected = wp.get_device(device)
    alias = "cpu:0" if expected.is_cpu else "gpu:0"
    assert select_device(alias, "float32") == expected
    assert select_device(expected, "float64") == expected


def test_cpu_worker_limit(device: str) -> None:
    """Validate explicit limits and the affinity based CPU default.

    Args:
        device: CPU or CUDA device.
    """
    model = rotor()
    if device != "cpu":
        runtime = model.prepare(backend="warp", device=device, num_worlds=7)
        assert runtime.num_threads is None
        assert runtime._cpu_pool is None
        with pytest.raises(ValueError, match="num_threads"):
            model.prepare(backend="warp", device=device, num_threads=2)
        return
    for invalid in (True, 0, -2, 1.5):
        with pytest.raises(ValueError, match="num_threads"):
            model.prepare(backend="warp", device=device, num_threads=invalid)
    with patch.object(
        workers.os, "sched_getaffinity", return_value={2, 4}, create=True
    ):
        runtime = model.prepare(backend="warp", device=device, num_worlds=7)
        assert runtime.num_threads == 2
    single = model.prepare(backend="warp", device=device, num_threads=8)
    assert single.num_threads == 1
    assert single._cpu_pool is None
