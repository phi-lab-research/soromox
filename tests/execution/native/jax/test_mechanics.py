"""JAX mechanical reference and transformation checks."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from soromox import model as sm
from soromox.execution import Status, UnsupportedQueryError
from tests.cases.mechanisms import Arm, compliant_arm, filtered_flexor
from tests.cases.references import arm_at_rest
from tests.execution.mechanical_cases import check_arm, check_rod, check_singular


@pytest.mark.parametrize("case", [check_arm, check_rod, check_singular])
def test_mechanical_reference(case: Callable) -> None:
    """Compare with independent physical calculations in double precision.

    Args:
        case: Reference calculation shared by JAX and Warp.
    """
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        case(
            lambda model: model.prepare(
                backend="jax", device="cpu", dtype="float64", num_worlds=2
            ),
            jnp.asarray,
            np.asarray,
        )


def test_compiled_arm() -> None:
    """Keep shared field derivatives and status available under JIT."""
    spec = compliant_arm()
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        run = spec.build().prepare(
            backend="jax", device="cpu", dtype="float64", num_worlds=2
        )
        params = run.parameters()
        x = run.state(params)

        def loss(m: jax.Array) -> tuple[jax.Array, Status]:
            """Sum accelerations while retaining diagnostics.

            Args:
                m: Forearm masses in kg, one per world.

            Returns:
                Scalar sum of angular accelerations and per-world status.
            """
            p = params.at[spec.links[-1]].set(mass=m)
            a, status = run.forward_dynamics(
                p, x, tau=jnp.array([[1.0, 0.0]]), errors="return"
            )
            return a.sum(), status

        gradient, status = jax.jit(jax.grad(loss, has_aux=True))(jnp.array([0.7, 0.9]))
        status.raise_if_failed()
        np.testing.assert_allclose(
            gradient, arm_at_rest(Arm(), [0.7, 0.9])[1].sum(axis=1)
        )


def test_layout_support_is_checked_at_query_binding() -> None:
    """Allow variable strain data while rejecting unsupported mechanics before tracing."""
    spec = filtered_flexor()
    model = spec.build(spatial_discretization=sm.GVS.legendre(order=1))
    run = model.prepare(backend="jax", device="cpu")
    state = run.state(run.parameters())
    assert state.q.shape == (1, model.num_generalized_coordinates)
    assert "constant strain" in run.explain("forward_dynamics")["unsupported"]
    with pytest.raises(UnsupportedQueryError, match="constant strain"):
        run.query("forward_dynamics")


def test_compiled_terms_and_inverse_dynamics() -> None:
    """Differentiate the compensation torque and return all terms through JIT."""
    spec = compliant_arm()
    run = spec.build().prepare(backend="jax", device="cpu", num_worlds=2)
    params = run.parameters()
    state = run.state(params)

    def loss(mass: jax.Array) -> tuple[jax.Array, tuple]:
        """Evaluate the torque needed to hold the elbow still.

        Args:
            mass: One shared forearm mass in kg.

        Returns:
            Total elbow torque in N m, named terms and both diagnostics.
        """
        p = params.at[spec.links[1]].set(mass=mass)
        terms, status = run.dynamics_terms(p, state, errors="return")
        effort, inverse_status = run.inverse_dynamics(
            p, state, jnp.zeros_like(state.v), errors="return"
        )
        return effort[:, 1].sum(), (terms, status, inverse_status)

    grad, (terms, status, inverse_status) = jax.jit(jax.grad(loss, has_aux=True))(
        jnp.array([0.8], dtype=jnp.float32)
    )
    status.raise_if_failed()
    inverse_status.raise_if_failed()
    assert len(jax.tree_util.tree_leaves(terms)) == 4
    np.testing.assert_allclose(terms.gravity_force[:, 1], -0.8 * 9.81 * 0.2, rtol=1e-6)
    np.testing.assert_allclose(grad, [-2 * 9.81 * 0.2], rtol=1e-6)
