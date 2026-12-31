"""Native JAX device selection."""

import jax
import pytest

from soromox.execution.jax.devices import configure_workers, select_device


def test_cpu_selection() -> None:
    """Resolve local indices and leave CPU scheduling to XLA."""
    cpu = select_device("cpu:0", "float32")
    assert cpu == jax.local_devices(backend="cpu")[0]
    with pytest.raises(ValueError, match="Unknown JAX device"):
        select_device(f"cpu:{jax.local_device_count(backend='cpu')}", "float32")
    with pytest.raises(ValueError, match="num_threads"):
        configure_workers(cpu, 4, 2)
    assert configure_workers(cpu, 4, None) == (None, None)
