"""Native recursive dynamics."""

from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from soromox import model as sm
from soromox.execution.jax.mechanics import motion, recursive
from tests.cases.mechanisms import filtered_flexor
from tests.execution.derivative_cases import check_forward_dynamics_derivatives


def test_factor_reuse() -> None:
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
            run = model.prepare(
                backend="jax",
                device="cpu",
                num_worlds=2,
                dtype="float64",
                forward_dynamics_solver="recursive",
            )
            check_forward_dynamics_derivatives(run, np.asarray)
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
    solve_block = recursive.solve_block

    def checked_solve(factor: jax.Array, rhs: jax.Array) -> jax.Array:
        """Check the precision policy during tracing, including on CPU.

        Args:
            factor: Local Cholesky factor.
            rhs: Combined coupling and load columns.

        Returns:
            Solution of the local equations.
        """
        assert jax.config.jax_default_matmul_precision == "highest"
        return solve_block(factor, rhs)

    with (
        jax.default_matmul_precision("tensorfloat32"),
        patch.object(
            motion, "eval_relative_motion", wraps=motion.eval_relative_motion
        ) as traversal,
        patch.object(recursive, "solve_block", wraps=checked_solve) as solve,
        patch.object(jnp.linalg, "cholesky", side_effect=AssertionError),
    ):
        jax.eval_shape(
            lambda p, x: run.forward_dynamics(p, x, errors="return"), params, state
        )
        assert jax.config.jax_default_matmul_precision == "tensorfloat32"
    traversal.assert_called_once()
    solve.assert_called_once()
    assert solve.call_args.args[1].shape == (2, 7)


@pytest.mark.parametrize("boundary_width", [0, 3, 6])
def test_combined_projection(boundary_width: int) -> None:
    """Compare combined condensation with separate inertia and load products.

    Args:
        boundary_width: Incoming directions at a root, planar or spatial block.
    """
    with jax.enable_x64(True):
        rng = np.random.default_rng(37)
        for width in (1, 2, 3, 6):
            size = boundary_width + width
            basis = rng.normal(size=(size, size))
            matrix = jnp.asarray(basis.T @ basis + np.eye(size))
            attachment = jnp.asarray(rng.normal(size=(boundary_width, size)))
            load = jnp.asarray(rng.normal(size=size))
            coupling = np.asarray(matrix[boundary_width:, :boundary_width])
            inertia = np.asarray(matrix[boundary_width:, boundary_width:])
            solved = np.linalg.solve(
                inertia, np.column_stack((coupling, load[boundary_width:]))
            )
            reduced = (
                np.asarray(matrix[:boundary_width, :boundary_width])
                - coupling.T @ solved[:, :boundary_width]
            )
            net = (
                np.asarray(load[:boundary_width])
                - coupling.T @ solved[:, boundary_width]
            )
            transform = np.asarray(attachment)
            expected = (
                np.linalg.cholesky(inertia),
                solved,
                transform.T @ reduced @ transform,
                transform.T @ net,
            )
            actual = recursive._condense(matrix, attachment, load)
            for value, reference in zip(actual, expected, strict=True):
                np.testing.assert_allclose(value, reference, atol=1e-12, rtol=1e-12)
