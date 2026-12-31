"""Independent checks of the shared motion traversal."""

from functools import partial
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from soromox import model as sm
from soromox.execution.jax.mechanics import strain_basis
from soromox.execution.jax.mechanics.kinematics import (
    eval_node_motion,
    eval_relative_motion,
    point_jacobians,
)
from soromox.execution.jax.mechanics.motion import attachment_motion_maps, eval_motion
from soromox.execution.mechanics import layout, traversal
from tests.cases.mechanisms import (
    CosineBasis,
    bending_rod,
    floating_rod_with_payload,
    hinged_tree,
    serial_model,
    uniform_rod,
)


def test_shared_motion() -> None:
    """Compare spatial columns and moving centers with differentiated poses."""
    with jax.enable_x64(True):
        model = serial_model()
        run = model.prepare(backend="jax", device="cpu", dtype="float64")
        params = run.parameters()
        motion_traversal = layout.build_dynamics_layout(model, 1).motion_traversal
        packed_params = jnp.concatenate(
            [params._leaves[key][0].ravel() for key in motion_traversal.fields]
        )
        reference_abscissas = jnp.asarray(motion_traversal.reference_abscissas[0])
        rng = np.random.default_rng(18)
        size = model.num_generalized_velocities
        q, v = jnp.asarray(rng.normal(0, 0.1, (2, size)))
        velocity_directions = jnp.asarray(rng.normal(size=(size, 2)))
        com = jnp.asarray(rng.normal(0, 0.01, (len(motion_traversal.targets), 3)))

        def poses(x: jax.Array) -> jax.Array:
            """Compose world poses without the recursive solver.

            Args:
                x: One trial configuration.

            Returns:
                World poses of all nodes.
            """
            return eval_node_motion(
                motion_traversal, packed_params, x, reference_abscissas
            )[0]

        def velocity(x: jax.Array) -> tuple[jax.Array, jax.Array]:
            """Differentiate mounted points along the velocity direction.

            Args:
                x: One trial configuration.

            Returns:
                Angular and center velocities at each mass.
            """
            pose, delta = jax.jvp(poses, (x,), (v,))
            twist = point_jacobians(pose, delta[..., None])[
                motion_traversal.targets, :, 0
            ]
            return twist[:, :3], twist[:, 3:] + jnp.einsum(
                "sij,sj->si", delta[motion_traversal.targets, :3, :3], com
            )

        (
            centers,
            positions,
            columns,
            omega,
            angular_bias_acceleration,
            linear_bias_acceleration,
            valid,
        ) = eval_motion(
            motion_traversal,
            packed_params,
            q,
            v,
            reference_abscissas,
            velocity_directions,
            com,
        )
        assert valid
        # A projection can change velocity without changing the physical columns.
        with patch("soromox.execution.jax.mechanics.motion.point_jacobians") as build:
            reused = eval_motion(
                motion_traversal,
                packed_params,
                q,
                -2 * v,
                reference_abscissas,
                velocity_directions,
                com,
                retained_columns=columns,
            )
        build.assert_not_called()
        assert reused[-1]
        assert reused[2] is columns
        np.testing.assert_allclose(reused[3], -2 * omega, atol=1e-11)
        np.testing.assert_allclose(reused[4], 4 * angular_bias_acceleration, atol=1e-11)
        np.testing.assert_allclose(reused[5], 4 * linear_bias_acceleration, atol=1e-11)
        pose = poses(q)
        expected = point_jacobians(pose, jax.jacfwd(poses)(q)) @ velocity_directions
        (spin, _), (angular, acceleration) = jax.jvp(velocity, (q,), (v,))
        np.testing.assert_allclose(
            centers[:, :3, :3], pose[motion_traversal.targets, :3, :3], atol=1e-12
        )
        np.testing.assert_allclose(positions, pose[:, :3, 3], atol=1e-12)
        np.testing.assert_allclose(columns, expected, atol=1e-11)
        np.testing.assert_allclose(omega, spin, atol=1e-11)
        np.testing.assert_allclose(angular_bias_acceleration, angular, atol=1e-11)
        np.testing.assert_allclose(linear_bias_acceleration, acceleration, atol=1e-11)


def test_attachment_motion_maps() -> None:
    """Transport a rotating parent and a local mode to an offset mass."""
    # A shared seed rotates the parent about z and the child about y.
    columns = jnp.array([[0, 0, 1, 1, 0, 0], [0, 1, 1, 1, 2, 3]], dtype=jnp.float32)
    for origin in (0.0, 8192.0):
        positions = origin + jnp.array([[0, 0, 0], [2, 0, 0]], dtype=jnp.float32)
        center = positions[1:] + jnp.array([0, 0, 1], dtype=jnp.float32)
        for centers, expected in ((None, [0, 0, 3]), (center, [1, 0, 3])):
            angular, linear = attachment_motion_maps(
                positions,
                columns[..., None],
                np.array([0]),
                np.array([1]),
                centers=centers,
            )
            # The incoming spin alone accounts for the target's y velocity.
            np.testing.assert_array_equal(angular[0, :, 6], [0, 1, 0])
            np.testing.assert_array_equal(linear[0, :, 6], expected)
            np.testing.assert_array_equal(linear[0, :, :6] @ columns[0], [1, 2, 0])


def test_local_strain_columns() -> None:
    """Compare padded local contractions to the full mixed-mode strain map."""
    trunk, short, long = (uniform_rod(name, 0.12) for name in ("trunk", "a", "b"))
    spec = (
        sm.ModelSpec(trunk)
        .attach(short, parent=trunk.tip)
        .attach(long, parent=trunk.tip)
    )
    modes = sm.LegendreBasis(
        order=1, strain_components=("kappa_z", "sigma_x"), mode_counts=(1, 2)
    )
    model = spec.build(
        spatial_discretization={
            trunk: sm.GVS(basis=modes),
            short: sm.GVS(basis=CosineBasis(strain_components=("kappa_y",))),
            long: sm.GVS.legendre(order=1, strain_components=("kappa_z",)),
        }
    )
    with jax.enable_x64(True):
        motion_traversal = layout.build_dynamics_layout(model, 1).motion_traversal
        params = model.prepare(
            backend="jax", device="cpu", dtype="float64"
        ).parameters()
        packed_params = jnp.concatenate(
            [params._leaves[key][0].ravel() for key in motion_traversal.fields]
        )
        rows = motion_traversal.steps[
            motion_traversal.steps[:, traversal.KIND] == traversal.BACKBONE
        ]
        q = jnp.arange(1, model.num_generalized_velocities + 1, dtype=jnp.float64)
        fraction = jnp.asarray(rows[:, traversal.LOWER])
        dense = strain_basis.eval_strain_basis(
            motion_traversal, jnp.asarray(rows), fraction, packed_params, traversal.LEFT
        )
        with patch.object(
            strain_basis, "_mode_values", wraps=strain_basis._mode_values
        ) as evaluate:
            actual = strain_basis.eval_strain_delta(
                motion_traversal, rows, fraction, packed_params, q, traversal.LEFT
            )
        assert evaluate.call_args.args[5].shape == (len(rows), 3)
        np.testing.assert_allclose(actual, dense @ q, atol=1e-13)


@pytest.mark.parametrize("case", ["mixed", "serial", "floating", "rigid"])
def test_grouped_motion(case: str) -> None:
    """Check the compact traversal and its tangent on any JAX device.

    Args:
        case: Planar and spatial branches, scalar joints, free root or rigid tree.
    """
    if case == "mixed":
        planar = bending_rod(rolling=False).link_layouts[0].link
        spatial = uniform_rod("spatial", 0.15)
        spec = sm.ModelSpec(planar, root_joint=sm.JointSpec.planar())
        model = spec.attach(spatial, parent=planar.tip).build(
            spatial_discretization=sm.GVS.legendre(
                order=1, strain_components=("kappa_z",)
            )
        )
    elif case == "serial":
        model = serial_model()
    elif case == "floating":
        model = floating_rod_with_payload()
    else:
        model = hinged_tree()

    with jax.enable_x64(True):
        motion_traversal = layout.build_dynamics_layout(model, 1).motion_traversal
        groups = motion_traversal.motion_groups
        packed = np.concatenate(
            (groups.fixed, *(g.indices for g in groups.strain), groups.joints)
        )
        np.testing.assert_array_equal(
            packed[groups.order], np.arange(len(motion_traversal.steps))
        )
        params = model.prepare(backend="jax", dtype="float64").parameters()
        packed_params = jnp.concatenate(
            [params._leaves[key][0].ravel() for key in motion_traversal.fields]
        )
        reference_abscissas = jnp.asarray(motion_traversal.reference_abscissas[0])
        q = jnp.linspace(0.1, 0.5, model.num_generalized_coordinates)
        tangent = jnp.cos(q)

        motion = partial(
            eval_relative_motion,
            motion_traversal,
            packed_params,
            reference_abscissas=reference_abscissas,
        )
        _, derivative, valid = jax.jvp(motion, (q,), (tangent,), has_aux=True)
        assert valid
        h = 2e-6
        difference = (motion(q + h * tangent)[0] - motion(q - h * tangent)[0]) / (2 * h)
        np.testing.assert_allclose(derivative, difference, atol=2e-9, rtol=2e-9)
        if case == "mixed":
            index = int(
                motion_traversal.steps[groups.strain[0].indices[0], traversal.FIELD]
            )
            invalid = packed_params.at[index + 1].set(0.1)
            assert not eval_relative_motion(
                motion_traversal, invalid, q, reference_abscissas
            )[1]
