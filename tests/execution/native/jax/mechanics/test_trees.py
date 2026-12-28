"""JAX open tree mechanics and sensitivity checks."""

from collections.abc import Callable
from functools import partial

import jax
import numpy as np
import pytest

from soromox import model as sm
from tests.cases.mechanisms import hinged_tree, mixed_tree, uniform_rod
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


@pytest.mark.parametrize("fork", [False, True])
@pytest.mark.parametrize(
    "precision, count, tolerance",
    [
        ("float64", 31, 1e-7),
        ("float32", 15, 0.01),
    ],
)
def test_deep_elimination(
    fork: bool, precision: str, count: int, tolerance: float
) -> None:
    """Detect growth of asymmetric coupling errors in long GVS mechanisms.

    Args:
        fork: Attach the last two links to the same parent.
        precision: Recursive solve precision.
        count: Number of deformable links.
        tolerance: Maximum relative acceleration error against double precision.
    """
    links = [uniform_rod(f"link{i}", 0.12) for i in range(count)]
    spec = sm.ModelSpec(links[0], gravity=(0, -9.81, 0))
    for i, child in enumerate(links[1:], 1):
        parent = i - 2 if fork and i == count - 1 else i - 1
        transform = sm.Transform(rpy=(0, 0, (-1) ** i * 0.18))
        joint = sm.JointSpec.fixed(parent_xform=transform)
        spec = spec.attach(child, parent=links[parent].tip, joint=joint)
    model = spec.build(
        spatial_discretization=sm.GVS.legendre(order=1, strain_components=("kappa_z",))
    )
    rng = np.random.default_rng(123)
    q = rng.normal(0, 0.1, (1, model.num_generalized_coordinates))
    v = rng.normal(0, 0.15, (1, model.num_generalized_velocities))

    def solve(solver: str, dtype: str) -> np.ndarray:
        """Compute acceleration using the specified solver.

        Args:
            solver: Forward dynamics algorithm.
            dtype: Runtime precision.

        Returns:
            Generalized acceleration for the same input state.
        """
        with jax.enable_x64(dtype == "float64"):
            runtime = model.prepare(
                backend="jax", device="cpu", dtype=dtype, forward_dynamics_solver=solver
            )
            params = runtime.parameters()
            state = runtime.state(
                params,
                q=runtime.import_arrays(q.astype(dtype)),
                v=runtime.import_arrays(v.astype(dtype)),
            )
            value, status = jax.jit(runtime.forward_dynamics, static_argnames="errors")(
                params, state, errors="return"
            )
            status.raise_if_failed()
            return np.asarray(value)

    reference = solve("dense", "float64")
    actual = solve("recursive", precision)
    assert np.linalg.norm(actual - reference) < tolerance * np.linalg.norm(reference)


def test_equal_width_forks() -> None:
    """Check changing parent maps and both load derivatives inside a scan."""
    links = [uniform_rod(f"link{i}", 0.12) for i in range(7)]
    spec = sm.ModelSpec(links[0])
    for child, parent in zip(links[1:], (0, 0, 1, 1, 4, 4), strict=True):
        spec = spec.attach(child, parent=links[parent].tip)
    model = spec.build(
        spatial_discretization=sm.GVS.legendre(order=1, strain_components=("kappa_z",))
    )
    with jax.enable_x64(True):
        results = []
        for solver in ("dense", "recursive"):
            run = model.prepare(
                backend="jax",
                device="cpu",
                dtype="float64",
                forward_dynamics_solver=solver,
            )
            params = run.parameters()
            state = run.state(params)
            load = run.import_arrays(
                np.linspace(0.01, 0.03, state.v.size).reshape(state.v.shape)
            )
            query = partial(run.forward_dynamics, params, state, errors="return")

            def acceleration(force: jax.Array, query: Callable = query) -> jax.Array:
                """Apply one load and return its generalized acceleration.

                Args:
                    force: External generalized force.
                    query: Bound forward dynamics evaluation.

                Returns:
                    One acceleration per generalized velocity.
                """
                return query(external_force=force)[0]

            fn = jax.jit(acceleration)
            value, tangent = jax.jvp(fn, (load,), (load,))
            _, pullback = jax.vjp(fn, load)
            results.append(np.asarray([value, tangent, pullback(load)[0]]))
        np.testing.assert_allclose(results[0], results[1], rtol=1e-8, atol=1e-8)


def test_cpu_workers_require_warp() -> None:
    """Reject Warp CPU execution settings on JAX."""
    with pytest.raises(ValueError, match="num_threads"):
        hinged_tree().prepare(backend="jax", device="cpu", num_threads=1)
