"""JAX mechanical reference and transformation checks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.cases.mechanisms import Arm, compliant_arm
from tests.cases.references import arm_at_rest
from tests.execution.mechanical_cases import check_arm, check_rod, check_singular


@pytest.mark.parametrize("case", [check_arm, check_rod, check_singular])
def test_mechanical_reference(case):
    """Compare with independent physical calculations in double precision."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        case(
            lambda model: model.prepare(
                backend="jax", device="cpu", dtype="float64", num_worlds=2
            ),
            jnp.asarray,
            np.asarray,
        )


def test_compiled_arm():
    """Keep shared field derivatives and status available under JIT."""
    spec = compliant_arm()
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        run = spec.build().prepare(
            backend="jax", device="cpu", dtype="float64", num_worlds=2
        )
        params = run.parameters()
        x = run.state(params)

        def loss(m):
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
