"""JAX mechanical reference and transformation checks."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from soromox import model as sm
from tests.cases.mechanisms import filtered_flexor
from tests.execution.mechanical_cases import MECHANICAL_CASES


@pytest.mark.parametrize("case,solver", MECHANICAL_CASES)
def test_mechanical_reference(case: Callable, solver: str) -> None:
    """Compare with independent physical calculations in double precision.

    Args:
        case: Reference calculation shared by JAX and Warp.
        solver: Forward dynamics algorithm.
    """
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        case(
            lambda model: model.prepare(
                backend="jax",
                device="cpu",
                dtype="float64",
                num_worlds=2,
                forward_dynamics_solver=solver,
            ),
            jnp.asarray,
            np.asarray,
        )


def test_layout_support_is_checked_at_query_binding() -> None:
    """Bind floating bases without evaluating the model."""
    spec = filtered_flexor().with_actuators()
    spec = sm.ModelSpec(spec.root, root_joint=sm.JointSpec.free("base"))
    model = spec.build(spatial_discretization=sm.GVS.legendre(order=1))
    run = model.prepare(backend="jax", device="cpu")
    assert run.query("forward_dynamics").name == "forward_dynamics"
