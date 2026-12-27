"""Native recursive dynamics."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from soromox import model as sm
from soromox.execution.status import StatusCode
from tests.cases.mechanisms import filtered_flexor, serial_model
from tests.execution.recursive_cases import (
    check_implicit,
    check_recursion,
    check_rod,
    moving_rod,
)


def test_recursion() -> None:
    """Exercise JAX recursive dynamics."""
    with jax.enable_x64(True):
        check_recursion("jax", "cpu", np.asarray)


@pytest.mark.parametrize("case", [serial_model, moving_rod])
def test_compiled_rod(case: Callable) -> None:
    """Check a compiled recursive solve against the assembled equation.

    Args:
        case: Mixed or floating model factory.
    """
    with jax.enable_x64(True):
        check_rod(case(), "jax", "cpu", np.asarray, jax.jit)


def test_singular_zero_load() -> None:
    """Require positive pivots even when the generalized load vanishes."""
    model = filtered_flexor().build(
        spatial_discretization=sm.GVS.legendre(order=1, strain_components=("kappa_z",))
    )
    run = model.prepare(
        backend="jax", device="cpu", num_worlds=2, forward_dynamics_solver="recursive"
    )
    p = (
        run.parameters()
        .at[model.spec.root]
        .set(density=jnp.array([1000.0, 0.0], dtype=jnp.float32))
    )
    a, status = jax.jit(run.forward_dynamics, static_argnames=("errors",))(
        p, run.state(p), errors="return"
    )
    np.testing.assert_array_equal(status.code, [0, StatusCode.SINGULAR])
    assert np.isnan(a[1]).all()


def test_implicit() -> None:
    """Check the residual and its transpose on a variable strain rod."""
    with jax.enable_x64(True):
        model = (
            filtered_flexor()
            .with_actuators()
            .build(
                spatial_discretization=sm.GVS.legendre(
                    order=1, cells=2, strain_components=("kappa_z",)
                )
            )
        )
        check_implicit(model, "jax", "cpu", np.asarray)
