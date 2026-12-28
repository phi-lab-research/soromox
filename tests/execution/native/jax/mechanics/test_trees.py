"""JAX open tree mechanics and sensitivity checks."""

import jax
import numpy as np
import pytest

from tests.cases.mechanisms import hinged_tree, mixed_tree
from tests.execution.derivative_cases import check_forward_dynamics_derivatives
from tests.execution.mechanical_cases import (
    check_branch_failures,
    check_hinged_tree,
    check_mixed_tree,
    check_nested_tree,
)


def test_tree_derivatives() -> None:
    """Check both directions through a shared GVS trunk and its child loads."""
    with jax.enable_x64(True):
        run = mixed_tree().prepare(
            backend="jax",
            device="cpu",
            dtype="float64",
            num_worlds=2,
            forward_dynamics_solver="recursive",
        )
        check_forward_dynamics_derivatives(run, np.asarray)


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_hinged_tree(solver: str) -> None:
    """Check the Y mechanism against independent rigid body mechanics.

    Args:
        solver: Solver used to recover coupled accelerations.
    """
    with jax.enable_x64(True):
        run = hinged_tree(reverse=solver == "recursive").prepare(
            backend="jax",
            device="cpu",
            dtype="float64",
            num_worlds=2,
            forward_dynamics_solver=solver,
        )
        check_hinged_tree(run, np.asarray)


def test_interior_fork() -> None:
    """Check two branches mounted on a variable strain trunk."""
    with jax.enable_x64(True):
        check_mixed_tree(
            lambda model: model.prepare(
                backend="jax", device="cpu", dtype="float64", num_worlds=2
            ),
            np.asarray,
        )


def test_nested_rollout() -> None:
    """Exercise nested branch reactions in a compiled JAX rollout."""
    with jax.enable_x64(True):
        check_nested_tree(
            lambda model: model.prepare(
                backend="jax",
                device="cpu",
                num_worlds=2,
                dtype="float64",
                forward_dynamics_solver="recursive",
            ),
            np.asarray,
        )


def test_branch_failures() -> None:
    """Check independent diagnostics after batched Cholesky solves."""
    with jax.enable_x64(True):
        check_branch_failures(
            lambda model: model.prepare(
                backend="jax",
                device="cpu",
                num_worlds=3,
                dtype="float64",
                forward_dynamics_solver="recursive",
            ),
            np.asarray,
        )
