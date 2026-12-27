"""Native recursive dynamics."""

from collections.abc import Callable
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from soromox import model as sm
from soromox.execution.jax.mechanics import motion, recursive
from soromox.execution.status import StatusCode
from tests.cases.mechanisms import filtered_flexor, serial_model
from tests.execution.recursive_dynamics_cases import (
    check_forward_dynamics_derivatives,
    check_recursive_dynamics,
    check_rod_dynamics,
    floating_rod_with_payload,
)


def test_recursive_dynamics() -> None:
    """Exercise JAX recursive dynamics."""
    with jax.enable_x64(True):
        check_recursive_dynamics("jax", "cpu", np.asarray)


@pytest.mark.parametrize("case", [serial_model, floating_rod_with_payload])
def test_compiled_rod(case: Callable) -> None:
    """Check a compiled recursive solve against the assembled equation.

    Args:
        case: Mixed or floating model factory.
    """
    with jax.enable_x64(True):
        check_rod_dynamics(case(), "jax", "cpu", np.asarray, jax.jit)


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
        with patch.object(
            recursive, "factor_block", wraps=recursive.factor_block
        ) as factor:
            check_forward_dynamics_derivatives(model, "jax", "cpu", np.asarray)
        factor.assert_called_once()


def test_inward_pass() -> None:
    """Trace one motion traversal and a single solve for coupling and load."""
    model = (
        filtered_flexor()
        .with_actuators()
        .build(
            spatial_discretization=sm.GVS.legendre(
                order=1, cells=4, strain_components=("kappa_z",)
            )
        )
    )
    run = model.prepare(
        backend="jax", device="cpu", forward_dynamics_solver="recursive"
    )
    params = run.parameters()
    state = run.state(params)
    with (
        patch.object(motion, "_traverse", wraps=motion._traverse) as traversal,
        patch.object(recursive, "solve_block", wraps=recursive.solve_block) as solve,
        patch.object(jnp.linalg, "cholesky", side_effect=AssertionError),
    ):
        jax.eval_shape(
            lambda p, x: run.forward_dynamics(p, x, errors="return"), params, state
        )
    traversal.assert_called_once()
    solve.assert_called_once()
    assert solve.call_args.args[1].shape == (2, 7)
