"""Native recursive dynamics."""

from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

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
