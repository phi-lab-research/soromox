"""Controller composition on JAX."""

import jax
import jax.numpy as jnp
import numpy as np

import soromox as smx
from tests.execution.feedback_cases import (
    check_feedback,
    check_mixed_feedback,
    direct_rotor,
)


def test_feedback() -> None:
    """Check model-based effort and sampled feedback."""
    with jax.enable_x64(True):
        check_feedback(
            "jax", "cuda:0" if jax.default_backend() == "gpu" else "cpu", np.asarray
        )
        check_mixed_feedback(
            "jax", "cuda:0" if jax.default_backend() == "gpu" else "cpu", np.asarray
        )


def test_nominal_feedback_gradient() -> None:
    """Differentiate through independent nominal parameters and both maps."""
    plant = direct_rotor().prepare(backend="jax")
    c = plant.controller(
        smx.control.ComputedTorqueTracker(model=direct_rotor()),
        state_map=lambda nominal, p, x: nominal.state(
            nominal.parameters(), q=x.q, v=x.v
        ),
        command_map=lambda run, p, x, f: run.control(u=2 * f),
    )
    p = plant.parameters()
    x = plant.state(p)
    a = jnp.ones_like(x.q)
    ref = c.reference(q=a, v=a)
    loop = plant.integrator(smx.RK4(), dt=0.001).closed_loop(c)

    def cost(kp: jax.Array) -> jax.Array:
        """Evaluate the accepted velocity.

        Args:
            kp: Proportional gain.

        Returns:
            Terminal speed.
        """
        result, _ = loop.step(
            p,
            c.parameters(kp=kp, kd=a),
            x,
            c.state(),
            ref,
            nominal_params=c.nominal.parameters(),
            errors="return",
        )
        return result[0].v.sum()

    grad = jax.jit(jax.grad(cost))(a)
    np.testing.assert_allclose(grad, 0.001998, rtol=1e-4)
