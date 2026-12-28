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


@pytest.mark.parametrize(
    "topology, count, precision, spatial, tolerance",
    [
        ("chain", 31, "float64", False, 1e-7),
        ("fork", 31, "float64", False, 1e-7),
        ("chain", 63, "float32", False, 0.002),
        ("fork", 63, "float32", False, 0.002),
        ("chain", 15, "float32", True, 0.004),
        ("binary", 15, "float32", True, 0.0005),
    ],
)
def test_deep_elimination(
    topology: str, count: int, precision: str, spatial: bool, tolerance: float
) -> None:
    """Compare every recursive solve with independent double precision assembly.

    Args:
        topology: Serial chain, distal fork or binary tree.
        count: Number of deformable links.
        precision: Recursive solve precision.
        spatial: Use bending in both planes and axial extension.
        tolerance: Maximum relative acceleration error per world.
    """
    links = [uniform_rod(f"link{i}", 0.12) for i in range(count)]
    spec = sm.ModelSpec(links[0], gravity=(0, -9.81, 0))
    for i, child in enumerate(links[1:], 1):
        parent = i - 1
        if topology == "binary":
            parent = (i - 1) // 2
        elif topology == "fork" and i == count - 1:
            parent -= 1
        roll, pitch = (0.1, -0.12) if spatial else (0.0, 0.0)
        transform = sm.Transform(rpy=(roll, pitch, (-1) ** i * 0.18))
        joint = sm.JointSpec.fixed(parent_xform=transform)
        spec = spec.attach(child, parent=links[parent].tip, joint=joint)
    components = ("kappa_y", "kappa_z", "sigma_x") if spatial else ("kappa_z",)
    model = spec.build(
        spatial_discretization=sm.GVS.legendre(order=1, strain_components=components)
    )
    num_worlds = 8 if spatial else 1
    rng = np.random.default_rng(123)
    q = rng.normal(0, 0.1, (num_worlds, model.num_generalized_coordinates)).astype(
        precision
    )
    v = rng.normal(0, 0.15, (num_worlds, model.num_generalized_velocities)).astype(
        precision
    )

    def solve(solver: str, dtype: str, device: str) -> np.ndarray:
        """Compute accelerations on the same rounded inputs.

        Args:
            solver: Forward dynamics algorithm.
            dtype: Runtime precision.
            device: CPU reference or available execution device.

        Returns:
            Generalized accelerations in world order.
        """
        with jax.enable_x64(dtype == "float64"):
            runtime = model.prepare(
                backend="jax",
                device=device,
                num_worlds=num_worlds,
                dtype=dtype,
                forward_dynamics_solver=solver,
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
            assert value.dtype == np.dtype(dtype)
            assert np.isfinite(np.asarray(value)).all()
            return np.asarray(value)

    with jax.default_device(jax.devices("cpu")[0]):
        reference = solve("dense", "float64", "cpu")
    device = "cuda:0" if jax.default_backend() == "gpu" else "cpu"
    with jax.default_matmul_precision("tensorfloat32"):
        actual = solve("recursive", precision, device)
        assert jax.config.jax_default_matmul_precision == "tensorfloat32"
    error = np.linalg.norm(actual - reference, axis=1)
    assert np.all(error < tolerance * np.linalg.norm(reference, axis=1))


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
