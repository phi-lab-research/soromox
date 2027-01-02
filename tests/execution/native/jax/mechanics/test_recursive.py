"""Native recursive dynamics."""

from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from soromox import model as sm
from soromox.execution.jax.math.linear_algebra import solve_policy
from soromox.execution.jax.mechanics import motion, recursive
from soromox.execution.jax.mechanics.inertia import project_spatial_inertia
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
            recursive, "factor_and_solve_block", wraps=recursive.factor_and_solve_block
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
    factor_and_solve_block = recursive.factor_and_solve_block

    def checked_solve(
        matrix: jax.Array, rhs: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Check the precision policy during tracing, including on CPU.

        Args:
            matrix: Local inertia.
            rhs: Combined coupling and load columns.

        Returns:
            Cholesky factor, forward substitution and solution of the local equations.
        """
        assert jax.config.jax_default_matmul_precision == "highest"
        return factor_and_solve_block(matrix, rhs)

    with (
        jax.default_matmul_precision("tensorfloat32"),
        patch.object(
            motion, "eval_relative_motion", wraps=motion.eval_relative_motion
        ) as traversal,
        patch.object(recursive, "factor_and_solve_block", wraps=checked_solve) as solve,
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


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("width", [9, 30])
def test_spatial_inertia_contraction(dtype: type[np.floating], width: int) -> None:
    """Check grouped kinetic forms and their derivatives against a sum over sites.

    Args:
        dtype: Precision of the motion maps, inertia tensors and masses.
        width: Combined boundary and local motion width.
    """
    rng = np.random.default_rng(18)
    with jax.enable_x64(True), jax.default_matmul_precision("highest"):
        columns = jnp.asarray(rng.normal(size=(2, 5, 6, width)), dtype=dtype)
        factors = jnp.asarray(rng.normal(size=(2, 5, 3, 3)), dtype=dtype)
        tensors = factors @ factors.mT
        masses = jnp.asarray(rng.uniform(size=(2, 5)), dtype=dtype)

        def project(motion: jax.Array, mass: jax.Array) -> jax.Array:
            """Project two blocks independently.

            Args:
                motion: Angular and linear columns at each site.
                mass: Mass at each site.

            Returns:
                Generalized inertia matrices in block order.
            """
            return jax.vmap(project_spatial_inertia)(
                motion[:, :, :3], motion[:, :, 3:], tensors, mass
            )

        value, derivative = jax.jvp(
            project, (columns, masses), (columns, jnp.ones_like(masses))
        )
        angular, linear = columns[:, :, :3], columns[:, :, 3:]
        gram = linear.mT @ linear
        expected = (
            angular.mT @ tensors @ angular + masses[..., None, None] * gram
        ).sum(1)
        tolerance = 2e-5 if dtype == np.float32 else 1e-12
        np.testing.assert_allclose(value, expected, atol=tolerance, rtol=tolerance)
        np.testing.assert_allclose(
            derivative, 2 * expected + gram.sum(1), atol=tolerance, rtol=tolerance
        )


@pytest.mark.parametrize("count", [1, 3, 8])
def test_composite_inertia_triangle(count: int) -> None:
    """Compare block assembly with full velocity maps at every body.

    Args:
        count: Number of serial blocks.
    """
    rng = np.random.default_rng(42)
    width = 3
    boundary = 6
    size = width + boundary
    dofs = width * count
    factors = rng.normal(size=(count, size, size))
    blocks = factors.transpose(0, 2, 1) @ factors + np.eye(size)
    maps = rng.normal(scale=0.15, size=(count, boundary, size))
    loads = rng.normal(size=(count, size))
    extra = rng.normal(size=(2, dofs))
    matrix = np.zeros((dofs, dofs))
    force = np.zeros(dofs)
    previous = np.zeros((size, dofs))
    for i in range(count):
        current = np.vstack(
            (maps[i] @ previous, np.eye(dofs)[i * width : (i + 1) * width])
        )
        matrix += current.T @ blocks[i] @ current
        force += current.T @ loads[i]
        previous = current
    with jax.enable_x64(True):
        actual, failed = recursive.solve_composite_inertia(
            jnp.asarray(blocks),
            jnp.asarray(loads),
            jnp.asarray(maps),
            jnp.asarray(extra),
            None,
        )
        assert not failed
        np.testing.assert_allclose(
            matrix @ actual, np.column_stack((force, extra.T)), atol=1e-11
        )


@pytest.mark.parametrize("policy", ["autodiff", "mixed"])
@pytest.mark.parametrize("additional", [None, True, False])
def test_composite_inertia_derivative(policy: str, additional: bool | None) -> None:
    """Check forward and reverse sensitivities of both triangles.

    Args:
        policy: Differentiate the factorization or use the implicit solve rule.
        additional: Include extra loads, skip them or omit the extra columns.
    """
    blocks = np.tile(np.eye(5), (2, 1, 1))
    links = np.zeros((2, 3, 5))
    links[1, 0, 3] = 1.0
    blocks[1, 0, 3] = blocks[1, 3, 0] = 0.25
    loads = np.zeros((2, 5))
    loads[:, 3:] = [[1.0, 2.0], [3.0, 4.0]]
    # Only the last local diagonal block changes. The assembled inertia
    # includes the transfer from the last link to its predecessor.
    inertia = np.diag([2.0, 1.0, 1.0, 1.0])
    inertia[0, 2] = inertia[2, 0] = 0.25
    delta = np.zeros_like(inertia)
    delta[2, 3] = delta[3, 2] = 0.5
    rhs = loads[:, 3:].ravel()
    extra = None
    if additional is not None:
        extra = np.array([[0.5, 1.0, 0.0, -1.0], [-0.5, 0.0, 2.0, 1.0]])
        rhs = np.column_stack((rhs, extra.T if additional else np.zeros_like(extra.T)))
    acceleration = np.linalg.solve(inertia, rhs)
    expected = np.linalg.solve(inertia, -delta @ acceleration)
    seed = np.arange(1, expected.size + 1, dtype=float).reshape(expected.shape)

    def solve(local: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Solve the two coupled blocks.

        Args:
            local: Kinetic blocks on boundary and internal velocities.

        Returns:
            Internal accelerations and the singularity flag.
        """
        return recursive.solve_composite_inertia(
            local,
            jnp.asarray(loads),
            jnp.asarray(links),
            None if extra is None else jnp.asarray(extra),
            additional,
        )

    token = solve_policy.set(policy)
    try:
        with jax.enable_x64(True):
            compiled = jax.jit(solve)
            local = jnp.asarray(blocks)
            actual, pullback, failed = jax.vjp(compiled, local, has_aux=True)
            assert not failed
            np.testing.assert_allclose(actual, acceleration, rtol=1e-12, atol=1e-13)
            (gradient,) = pullback(jnp.asarray(seed))
            for row, column in ((3, 4), (4, 3)):
                direction = jnp.zeros_like(local).at[1, row, column].set(1.0)
                _, derivative, _ = jax.jvp(
                    compiled, (local,), (direction,), has_aux=True
                )
                np.testing.assert_allclose(derivative, expected, rtol=1e-12, atol=1e-13)
                np.testing.assert_allclose(
                    gradient[1, row, column],
                    np.vdot(seed, expected),
                    rtol=1e-12,
                    atol=1e-13,
                )
            assert compiled(local.at[1, 4, 4].set(0.0))[1]
    finally:
        solve_policy.reset(token)
