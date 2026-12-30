"""Actuator projection in JAX."""

import jax
import jax.numpy as jnp
import numpy as np

from tests.execution.actuation_cases import (
    check_actuation,
    check_coordinate_transmissions,
    check_mixed_actuation,
    check_transmissions,
    mixed_actuators,
)


def test_actuation() -> None:
    """Exercise the two physical references with JAX arrays."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        check_actuation(
            lambda m: m.prepare(
                backend="jax", device="cpu", num_worlds=2, dtype="float64"
            ),
            jnp.asarray,
            np.asarray,
        )


def test_coordinate_transmissions() -> None:
    """Check joint and strain transmission coordinates."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        check_coordinate_transmissions(
            lambda m: m.prepare(
                backend="jax", device="cpu", num_worlds=2, dtype="float64"
            ),
            jnp.asarray,
            np.asarray,
        )


def test_transmissions() -> None:
    """Exercise the two physical references with JAX arrays."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        check_transmissions(
            lambda m: m.prepare(
                backend="jax", device="cpu", num_worlds=2, dtype="float64"
            ),
            jnp.asarray,
            np.asarray,
        )


def test_mixed_actuation() -> None:
    """Check channel ordering and independent filter states under JAX."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        runtime = mixed_actuators().prepare(
            backend="jax", device="cpu", num_worlds=2, dtype="float64"
        )
        check_mixed_actuation(runtime, jnp.asarray, np.asarray)


def test_compiled_virtual_work() -> None:
    """Compare projected velocities to differentiated routed displacements."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        runtime = mixed_actuators().prepare(
            backend="jax", device="cpu", num_worlds=2, dtype="float64"
        )
        params = runtime.parameters()
        state = runtime.state(
            params,
            q=jnp.array([[0.4, 0.2, 0.8, 0.1, -0.1]]),
            v=jnp.arange(10.0).reshape(2, 5),
        )

        def coordinates(q: jax.Array) -> jax.Array:
            """Evaluate displacements with the supplied positions.

            Args:
                q: Batched joint positions and strain coefficients.

            Returns:
                Signed displacements in effort order.
            """
            return runtime.transmission_coordinates(
                params, state.at.set(q=q), errors="return"
            )[0]

        _, rates = jax.jit(lambda q, v: jax.jvp(coordinates, (q,), (v,)))(
            state.q, state.v
        )
        np.testing.assert_allclose(
            rates, runtime.transmission_rates(params, state), atol=1e-14
        )
