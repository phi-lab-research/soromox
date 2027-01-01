"""Native floating base motion."""

import jax
import jax.numpy as jnp
import numpy as np

from soromox import model as sm
from tests.cases.mechanisms import uniform_rod
from tests.execution.base_cases import check_base, check_configuration_rows
from tests.execution.integration_cases import rotor


def test_base() -> None:
    """Exercise JAX roots."""
    with jax.enable_x64(True):
        check_base("jax", "cpu", np.asarray)


def test_configuration_rows() -> None:
    """Broadcast shared configurations and velocities on JAX."""
    with jax.enable_x64(True):
        check_configuration_rows("jax", "cpu", np.asarray)


def test_traced_configuration_difference() -> None:
    """Return invalid rotation markers inside jit without reading a tracer."""
    model = sm.ModelSpec(rotor().spec.root, root_joint=sm.JointSpec.free()).build()
    run = model.prepare(backend="jax", device="cpu", num_worlds=2)
    q = run.state(run.parameters()).q
    target = run.import_arrays(
        np.array([[0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 1, 1, 0, 0]], dtype=np.float32)
    )
    displacement = jax.jit(run.configuration_difference)(q, target)
    assert np.isnan(displacement[0, :3]).all()
    np.testing.assert_allclose(displacement[1], [0, 0, 0, 1, 0, 0])


def test_floating_rod_jacobian() -> None:
    """Check geometric root and internal strain directions at a rotated base."""
    with jax.enable_x64(True):
        link = uniform_rod("rod", 0.3)
        model = sm.ModelSpec(link, root_joint=sm.JointSpec.free()).build(
            spatial_discretization=sm.GVS.legendre(
                order=1, strain_components=("kappa_z",)
            )
        )
        run = model.prepare(backend="jax", dtype="float64")
        params = run.parameters()
        initial = run.state(params)
        q = run.retract_configuration(
            initial.q,
            run.import_arrays(np.array([[0.3, -0.4, 0.2, 0.1, 0.4, 0.0, 0.3, 0.2]])),
        )
        jacobian = run.jacobian(params, run.state(params, q=q), link.tip)[0]

        def pose(displacement: jax.Array) -> jax.Array:
            """Evaluate the tip after a tangent displacement.

            Args:
                displacement: Base twist and strain increments.

            Returns:
                Homogeneous tip transform.
            """
            position = run.retract_configuration(q, displacement[None])
            return run.forward_kinematics(
                params, run.state(params, q=position), link.tip, errors="return"
            )[0][0]

        zero = jnp.zeros(8)
        rotation = pose(zero)[:3, :3]
        rates = jax.jacfwd(pose)(zero)
        spin = jnp.einsum("ijk,lj->ilk", rates[:3, :3], rotation)
        angular = spin[jnp.array([2, 0, 1]), jnp.array([1, 2, 0])]
        np.testing.assert_allclose(
            jacobian, jnp.vstack((angular, rates[:3, 3])), atol=1e-11
        )
