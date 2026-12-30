"""JAX open tree mechanics and sensitivity checks."""

from collections.abc import Callable
from functools import partial

import jax
import numpy as np
import pytest

from soromox import model as sm
from soromox.execution.arrays import State
from tests.cases.mechanisms import hinged_tree, mixed_tree, uniform_rod
from tests.execution.derivative_cases import check_forward_dynamics_derivatives
from tests.execution.mechanical_cases import (
    check_branch_failures,
    check_hinged_tree,
    check_inertia_rank,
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
    # Translate the mount before composing subintervals that are not exactly
    # representable in float32. Gravity and the equations are translation invariant.
    mount = sm.Transform(xyz=(100.0, 0.0, 0.0)) if spatial else sm.Transform()
    spec = sm.ModelSpec(
        links[0],
        root_joint=sm.JointSpec.fixed(parent_xform=mount),
        gravity=(0, -9.81, 0),
    )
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
            if solver == "recursive":
                # The two inward reductions use different parent maps along
                # this equal-width run. Check against dense assembly.
                terms = jax.jit(run.dynamics_terms, static_argnames="errors")(
                    params, state, errors="return"
                )[0]
                expected = (terms.inertia_matrix @ load[..., None])[..., 0]
                product = jax.jit(run.inertia_product, static_argnames="errors")(
                    params, state, load, errors="return"
                )[0]
                effort = jax.jit(run.inverse_dynamics, static_argnames="errors")(
                    params, state, load, errors="return"
                )[0]
                np.testing.assert_allclose(product, expected, rtol=1e-9, atol=1e-11)
                np.testing.assert_allclose(
                    effort,
                    expected
                    + terms.gravity_force
                    + terms.coriolis_force
                    + terms.passive_force,
                    rtol=1e-9,
                    atol=1e-11,
                )
            results.append(np.asarray([value, tangent, pullback(load)[0]]))
        np.testing.assert_allclose(results[0], results[1], rtol=1e-8, atol=1e-8)


def test_cpu_workers_require_warp() -> None:
    """Reject Warp CPU execution settings on JAX."""
    with pytest.raises(ValueError, match="num_threads"):
        hinged_tree().prepare(backend="jax", device="cpu", num_threads=1)


@pytest.mark.parametrize("joint", [sm.JointSpec.planar(), sm.JointSpec.free()])
def test_translated_root(joint: sm.JointSpec) -> None:
    """Keep absolute frame positions and root motion in translated dynamics.

    Args:
        joint: A planar or floating base with translational coordinates.
    """
    rod = uniform_rod("rod", 0.137)
    model = sm.ModelSpec(rod, root_joint=joint).build(
        spatial_discretization=sm.GVS.legendre(order=1, strain_components=("kappa_z",))
    )
    run = model.prepare(
        backend="jax",
        dtype="float32",
        num_worlds=2,
        forward_dynamics_solver="recursive",
    )
    params = run.parameters()
    q = np.asarray(run.state(params).q).copy()
    q[:, -2:] = (0.3, -0.13)
    q[1, 4 if joint.kind == "free" else 1] = 100.0
    v = np.broadcast_to(
        np.linspace(0.1, 0.6, model.num_generalized_velocities),
        (2, model.num_generalized_velocities),
    )
    x = run.state(
        params, q=run.import_arrays(q), v=run.import_arrays(v.astype(np.float32))
    )

    def evaluate(state: State) -> tuple[jax.Array, ...]:
        """Evaluate poses and forces for two copies at different origins.

        Args:
            state: Equal velocities and strains, translated base positions.

        Returns:
            Tip frames, accelerations, inverse efforts and inertia products.
        """
        return (
            run.forward_kinematics(params, state, rod.tip, errors="return")[0],
            run.forward_dynamics(params, state, errors="return")[0],
            run.inverse_dynamics(params, state, state.v, errors="return")[0],
            run.inertia_product(params, state, state.v, errors="return")[0],
        )

    frames, *mechanics = jax.jit(evaluate)(x)
    np.testing.assert_allclose(
        frames[1, :3, 3] - frames[0, :3, 3], [100, 0, 0], atol=1e-5
    )
    for result in mechanics:
        assert np.isfinite(result).all()
        np.testing.assert_allclose(result[0], result[1], rtol=1e-5, atol=1e-6)
    # A zeroed root velocity column could also produce identical forces in
    # both worlds. Compare with the inertia of the unshifted model.
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        dense = model.prepare(backend="jax", device="cpu", dtype="float64")
        fields = dense.parameters()
        initial = dense.state(
            fields,
            q=dense.import_arrays(q[:1].astype(np.float64)),
            v=dense.import_arrays(v[:1].copy()),
        )
        terms, status = jax.jit(dense.dynamics_terms, static_argnames="errors")(
            fields, initial, errors="return"
        )
        status.raise_if_failed()
        inertia = np.asarray(terms.inertia_matrix[0])
        bias = np.asarray(
            (terms.gravity_force + terms.coriolis_force + terms.passive_force)[0]
        )
        product = inertia @ v[0]
        expected = (np.linalg.solve(inertia, -bias), product + bias, product)
        for value, reference in zip(mechanics, expected, strict=True):
            error = np.linalg.norm(np.asarray(value[1]) - reference)
            assert error < 0.004 * np.linalg.norm(reference)


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_inertia_rank(solver: str) -> None:
    """Reject insufficient quadrature before a positive pivot can hide it.

    Args:
        solver: Dense or recursive forward dynamics.
    """
    check_inertia_rank(
        lambda model: model.prepare(
            backend="jax",
            device="cpu",
            dtype="float32",
            num_worlds=2,
            forward_dynamics_solver=solver,
        )
    )
