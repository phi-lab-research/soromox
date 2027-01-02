"""Independent checks of the shared motion traversal."""

from functools import partial
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from soromox import model as sm
from soromox.execution.jax.mechanics import strain_basis
from soromox.execution.jax.mechanics.inertia import SpatialMotionColumns
from soromox.execution.jax.mechanics.kinematics import (
    eval_node_motion,
    eval_relative_motion,
    point_jacobians,
)
from soromox.execution.jax.mechanics.links import eval_link_motion
from soromox.execution.jax.mechanics.motion import (
    attachment_motion_maps,
    eval_mass_motion,
    eval_motion,
)
from soromox.execution.mechanics import layout, traversal
from soromox.execution.mechanics.blocks import elimination_schedule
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
        with patch(
            "soromox.execution.jax.mechanics.motion.eval_relative_motion",
            wraps=eval_relative_motion,
        ) as evaluate:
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
        if evaluate.called:
            assert evaluate.call_args.kwargs["directions"].shape[-1] == 1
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
        _, dense, bias, valid = eval_mass_motion(
            motion_traversal,
            packed_params,
            q,
            v,
            reference_abscissas,
            com,
            compute_bias=True,
            retained_columns=None,
        )
        assert valid

        def centers_at(x: jax.Array) -> jax.Array:
            """Shift independent poses to the attachment centers.

            Args:
                x: Trial generalized coordinates.

            Returns:
                Homogeneous center transforms.
            """
            frames = poses(x)[motion_traversal.targets]
            return frames.at[:, :3, 3].add(
                jnp.einsum("sij,sj->si", frames[:, :3, :3], com)
            )

        full = point_jacobians(centers_at(q), jax.jacfwd(centers_at)(q))
        np.testing.assert_allclose(dense.angular, full[:, :3], atol=1e-11)
        np.testing.assert_allclose(dense.linear, full[:, 3:], atol=1e-11)
        _, retained, _, _ = eval_mass_motion(
            motion_traversal,
            packed_params,
            q,
            -v,
            reference_abscissas,
            com,
            compute_bias=True,
            retained_columns=dense,
        )
        assert retained is dense
        np.testing.assert_allclose(
            bias, jnp.concatenate((angular, acceleration), axis=1), atol=1e-11
        )
        np.testing.assert_allclose(columns.angular, expected[:, :3], atol=1e-11)
        np.testing.assert_allclose(columns.linear, expected[:, 3:], atol=1e-11)
        np.testing.assert_allclose(omega, spin, atol=1e-11)
        np.testing.assert_allclose(angular_bias_acceleration, angular, atol=1e-11)
        np.testing.assert_allclose(linear_bias_acceleration, acceleration, atol=1e-11)


def test_attachment_motion_maps() -> None:
    """Transport a rotating parent and a local mode to an offset mass."""
    # The parent rotates about z and the child has its own y rotation.
    columns = jnp.array([[0, 0, 1, 1, 0, 0], [0, 1, 0, 0, 0, 3]], dtype=jnp.float32)
    for origin in (0.0, 8192.0):
        positions = origin + jnp.array([[0, 0, 0], [2, 0, 0]], dtype=jnp.float32)
        center = positions[1:] + jnp.array([0, 0, 1], dtype=jnp.float32)
        for centers, expected in ((None, [0, 0, 3]), (center, [1, 0, 3])):
            angular, linear = attachment_motion_maps(
                positions,
                SpatialMotionColumns(columns[:, :3, None], columns[:, 3:, None]),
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
        directions = jnp.stack((q, q[::-1], -q), axis=1)
        with patch.object(
            strain_basis, "_mode_values", wraps=strain_basis._mode_values
        ) as evaluate:
            sample = strain_basis.sample_strain_basis(
                motion_traversal, rows, fraction, packed_params, traversal.LEFT
            )
            actual = sample(q)
            columns = sample(directions)
        assert evaluate.call_count == 1
        assert evaluate.call_args.args[5].shape == (len(rows), 3)
        np.testing.assert_allclose(actual, dense @ q, atol=1e-13)
        np.testing.assert_allclose(columns, dense @ directions, atol=1e-13)
        schedule = elimination_schedule(motion_traversal)
        selectors = jnp.eye(schedule.width)[schedule.local_columns]
        padded = strain_basis.sample_strain_basis(
            motion_traversal,
            rows,
            fraction,
            packed_params,
            traversal.LEFT,
            local_columns=schedule.local_columns,
        )(selectors)
        np.testing.assert_allclose(padded, dense @ selectors, atol=1e-13)


def test_canonical_strain_columns() -> None:
    """Skip the identity product only for complete local columns in basis order."""
    proximal, distal = (uniform_rod(name, 0.12) for name in ("proximal", "distal"))
    model = (
        sm.ModelSpec(proximal)
        .attach(distal, parent=proximal.tip)
        .build(
            spatial_discretization=sm.GVS.legendre(
                order=3, strain_components=("kappa_y", "kappa_z")
            )
        )
    )
    with jax.enable_x64(True):
        motion_traversal = layout.build_dynamics_layout(model, 1).motion_traversal
        schedule = elimination_schedule(motion_traversal)
        params = model.prepare(backend="jax", dtype="float64").parameters()
        packed_params = jnp.concatenate(
            [params._leaves[key][0].ravel() for key in motion_traversal.fields]
        )
        rows = motion_traversal.steps[
            motion_traversal.steps[:, traversal.KIND] == traversal.BACKBONE
        ]
        fraction = jnp.asarray(rows[:, traversal.LOWER])
        local = schedule.local_columns
        identity = jnp.eye(schedule.width)
        evaluate = partial(
            strain_basis.sample_strain_basis,
            motion_traversal,
            rows,
            packed_params=packed_params,
            slot=traversal.LEFT,
        )

        def direct(abscissas: jax.Array) -> jax.Array:
            """Evaluate canonical columns at a batch of sample positions.

            Args:
                abscissas: Normalized link coordinates.

            Returns:
                Local strain columns at each position.
            """
            return evaluate(abscissas, local_columns=local)(identity[local])

        dense = partial(
            strain_basis.eval_strain_basis,
            motion_traversal,
            jnp.asarray(rows),
            packed_params=packed_params,
            slot=traversal.LEFT,
        )
        expected = dense(fraction)
        np.testing.assert_allclose(
            jax.jit(direct)(fraction), expected @ identity[local], atol=1e-13
        )
        equations = jax.make_jaxpr(direct)(fraction).jaxpr.eqns
        assert all(eqn.primitive.name != "dot_general" for eqn in equations)
        reordered = (local + 1) % schedule.width
        columns = evaluate(fraction, local_columns=reordered)(identity[reordered])
        np.testing.assert_allclose(columns, expected @ identity[reordered], atol=1e-13)
        arbitrary = jnp.cos(identity[local])
        np.testing.assert_allclose(
            evaluate(fraction)(arbitrary), expected @ arbitrary, atol=1e-13
        )
        tangent = jnp.ones_like(fraction)
        _, derivative = jax.jvp(direct, (fraction,), (tangent,))
        _, reference = jax.jvp(dense, (fraction,), (tangent,))
        np.testing.assert_allclose(derivative, reference @ identity[local], atol=1e-13)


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


def test_stationary_rigid_link() -> None:
    """Keep empty velocity columns for a fixed rigid mechanism."""
    model = sm.ModelSpec(uniform_rod("fixed", 0.2)).build(
        spatial_discretization=sm.GVS.rigid()
    )
    run = model.prepare(backend="jax", num_worlds=2, forward_dynamics_solver="dense")
    params = run.parameters()
    state = run.state(params)
    assert run.gravity_force(params, state).shape == (2, 0)
    assert run.dynamics_terms(params, state).inertia_matrix.shape == (2, 0, 0)
    assert run.forward_dynamics(params, state).shape == (2, 0)


@pytest.mark.parametrize("plane", [None, "xy"])
def test_short_distal_link(plane: str | None) -> None:
    """Check the integral of the bending displacement s²/2 in single precision.

    Args:
        plane: Spatial or planar strain representation.
    """
    lengths = (0.2, 0.2, 0.2, 0.001)
    links = [
        sm.LinkSpec(
            f"rod_{i}",
            length=length,
            density=1000.0,
            cross_section=sm.CrossSection.circular(radius=0.0005),
            reference_strain=(0, 0, 0, 1, 0, 0),
            strain_plane=plane,
            material=sm.IsotropicMaterial(2.5e5, 0.25),
        )
        for i, length in enumerate(lengths)
    ]
    spec = sm.ModelSpec(links[0], gravity=(0.0, -9.81, 0.0))
    for parent, child in zip(links[:-1], links[1:], strict=True):
        spec = spec.attach(child, parent=parent.tip)
    model = spec.build(
        spatial_discretization=sm.GVS.legendre(order=0, strain_components=("kappa_z",))
    )
    run = model.prepare(backend="jax", dtype="float32")
    params = run.parameters()
    gravity = run.gravity_force(params, run.state(params))
    expected = 1000 * np.pi * 0.0005**2 * 9.81 * lengths[-1] ** 3 / 6
    np.testing.assert_allclose(gravity[0, -1], expected, rtol=2e-6, atol=0)


def test_planar_mass_motion() -> None:
    """Keep only planar quantities at mass sites and when reusing columns."""
    model = bending_rod(rolling=False, order=2)
    run = model.prepare(backend="jax", device="cpu")
    params = run.parameters()
    path = layout.build_dynamics_layout(model, 1).mass_traversal
    packed = jnp.concatenate([params._leaves[key][0].ravel() for key in path.fields])
    q = jnp.full(model.num_generalized_coordinates, 0.2, dtype=packed.dtype)
    sites = len(path.targets)
    args = (
        path,
        packed,
        q,
        q,
        jnp.asarray(path.reference_abscissas[0], dtype=q.dtype),
        jnp.full((sites, 3), 0.01, dtype=q.dtype),
    )
    centers, columns, bias, valid = eval_mass_motion(
        *args, compute_bias=True, retained_columns=None
    )
    assert valid
    assert centers.shape == (sites, 2)
    assert columns.shape == (sites, 3, len(q))
    assert bias.shape == (sites, 3)
    reused = eval_mass_motion(*args, compute_bias=True, retained_columns=columns)
    for value, expected in zip(reused, (centers, columns, bias, valid), strict=True):
        np.testing.assert_allclose(value, expected)


@pytest.mark.parametrize("planar", [False, True])
def test_magnus_directions_and_bias(planar: bool) -> None:
    """Differentiate the primal increments to check arbitrary columns and bias.

    Args:
        planar: Use a cubic planar rod or an articulated spatial mechanism.
    """
    model = bending_rod(rolling=False, order=3) if planar else serial_model()
    path = layout.build_dynamics_layout(
        model, 1, sample_polynomials=True
    ).motion_traversal
    rng = np.random.default_rng(872)
    with jax.enable_x64(True):
        params = model.prepare(
            backend="jax", device="cpu", dtype="float64"
        ).parameters()
        packed = jnp.asarray(
            np.concatenate(
                [np.asarray(params._leaves[key][0]).ravel() for key in path.fields]
            )
        )
        q = jnp.asarray(rng.normal(size=model.num_generalized_coordinates) * 0.04)
        directions = jnp.asarray(rng.normal(size=(q.size, 5)) * 0.1)
        velocity = directions[:, -1]
        evaluate = partial(
            eval_link_motion,
            path,
            jnp.asarray(path.steps),
            packed,
            reference_abscissas=jnp.asarray(path.reference_abscissas[0]),
            planar=path.is_planar,
        )

        def increments(position: jax.Array) -> jax.Array:
            """Evaluate the primal motion without requesting any rates.

            Args:
                position: Generalized coordinates.

            Returns:
                Stacked exponential coordinates for the backbone increments.
            """
            return jnp.concatenate(evaluate(position)[0])

        _, columns, bias, valid = evaluate(q, directions=directions, compute_bias=True)
        jacobian = jax.jacfwd(increments)
        expected, derivative = jax.jvp(jacobian, (q,), (velocity,))
        assert valid
        np.testing.assert_allclose(
            jnp.concatenate(columns), expected @ directions, atol=1e-13
        )
        np.testing.assert_allclose(
            jnp.concatenate(bias), derivative @ velocity, atol=1e-13
        )
