"""Native JAX device selection."""

import jax
import numpy as np
import pytest

import soromox as smx
from soromox.execution.jax.devices import configure_workers, select_device
from tests.execution.integration_cases import rotor


def test_cpu_selection() -> None:
    """Resolve local indices and leave CPU scheduling to XLA."""
    cpu = select_device("cpu:0", "float32")
    assert cpu == jax.local_devices(backend="cpu")[0]
    with pytest.raises(ValueError, match="Unknown JAX device"):
        select_device(f"cpu:{jax.local_device_count(backend='cpu')}", "float32")
    with pytest.raises(ValueError, match="num_threads"):
        configure_workers(cpu, 4, 2)
    assert configure_workers(cpu, 4, None) == (None, None)


@pytest.mark.parametrize("worlds", [1, 5])
def test_world_mesh(worlds: int) -> None:
    """Compare endpoints and sensitivities including an uneven final shard.

    Args:
        worlds: Number of independent rotors.
    """
    devices = jax.local_devices(backend="cpu")[:2]
    mesh = jax.sharding.Mesh(np.array(devices), ("world",))
    model = rotor()
    commands = np.arange(worlds, dtype=np.float32)[:, None]

    def evaluate(device: str | jax.sharding.Mesh) -> tuple[np.ndarray, ...]:
        """Run a held input and resume from the returned checkpoint.

        Args:
            device: Single CPU or world mesh.

        Returns:
            State history, resumed velocities and terminal command gradient.
        """
        run = model.prepare(
            backend="jax", device=device, num_worlds=worlds, dtype="float32"
        )
        solver = run.integrator(smx.SemiImplicitEuler(), dt=0.001)
        params = run.parameters()
        initial = run.state(params)
        motor = run.import_arrays(commands)

        def advance(command: jax.Array) -> tuple:
            """Run the compiled plant.

            Args:
                command: One input per world.

            Returns:
                Saved states and diagnostics.
            """
            return solver.rollout(
                params,
                initial,
                run.control(motor=command),
                duration=0.003,
                save_dt=0.001,
                errors="return",
            )

        result, status = advance(motor)
        status.raise_if_failed()
        np.testing.assert_array_equal(status.world_id, np.arange(worlds))
        resumed = solver.resume(
            result.continuation,
            params,
            run.control(motor=run.import_arrays(commands[:1])),
            duration=0.002,
        )
        gradient = jax.jit(
            jax.grad(lambda u: advance(u)[0].continuation.state.v.sum())
        )(motor)
        return tuple(
            map(np.asarray, (result.state.v, resumed.continuation.state.v, gradient))
        )

    for actual, expected in zip(evaluate(mesh), evaluate("cpu"), strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-8)
