"""Independent checks of the shared motion traversal."""

import jax
import jax.numpy as jnp
import numpy as np

from soromox.execution.jax.mechanics.kinematics import eval_node_motion, point_jacobians
from soromox.execution.jax.mechanics.motion import eval_motion
from soromox.execution.mechanics import layout
from tests.cases.mechanisms import serial_model


def test_shared_motion() -> None:
    """Compare spatial columns and moving centers with differentiated poses."""
    with jax.enable_x64(True):
        model = serial_model()
        run = model.prepare(backend="jax", device="cpu", dtype="float64")
        params = run.parameters()
        path = layout.dynamics(model, 1).path
        fields = jnp.concatenate(
            [params._leaves[key][0].ravel() for key in path.fields]
        )
        grid = jnp.asarray(path.coordinates[0])
        rng = np.random.default_rng(18)
        size = model.num_generalized_velocities
        q, v = jnp.asarray(rng.normal(0, 0.1, (2, size)))
        seeds = jnp.asarray(rng.normal(size=(size, 2)))
        com = jnp.asarray(rng.normal(0, 0.01, (len(path.targets), 3)))

        def poses(x: jax.Array) -> jax.Array:
            """Compose world poses without the recursive solver.

            Args:
                x: One trial configuration.

            Returns:
                World poses of all nodes.
            """
            return eval_node_motion(path, fields, x, grid)[0]

        def velocity(x: jax.Array) -> tuple[jax.Array, jax.Array]:
            """Differentiate mounted points along the velocity direction.

            Args:
                x: One trial configuration.

            Returns:
                Angular and center velocities at each mass.
            """
            pose, delta = jax.jvp(poses, (x,), (v,))
            twist = point_jacobians(pose, delta[..., None])[path.targets, :, 0]
            return twist[:, :3], twist[:, 3:] + jnp.einsum(
                "sij,sj->si", delta[path.targets, :3, :3], com
            )

        (
            centers,
            columns,
            omega,
            angular_bias_acceleration,
            linear_bias_acceleration,
            valid,
        ) = eval_motion(path, fields, q, v, grid, seeds, com)
        assert valid
        pose = poses(q)
        expected = point_jacobians(pose, jax.jacfwd(poses)(q)) @ seeds
        offset = pose[:, :3, 3]
        linear = columns[:, 3:] - jnp.cross(offset[:, None], columns[:, :3].mT).mT
        (spin, _), (angular, acceleration) = jax.jvp(velocity, (q,), (v,))
        np.testing.assert_allclose(
            centers[:, :3, :3], pose[path.targets, :3, :3], atol=1e-12
        )
        np.testing.assert_allclose(columns[:, :3], expected[:, :3], atol=1e-11)
        np.testing.assert_allclose(linear, expected[:, 3:], atol=1e-11)
        np.testing.assert_allclose(omega, spin, atol=1e-11)
        np.testing.assert_allclose(angular_bias_acceleration, angular, atol=1e-11)
        np.testing.assert_allclose(linear_bias_acceleration, acceleration, atol=1e-11)
