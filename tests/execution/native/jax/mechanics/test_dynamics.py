"""JAX mechanical reference and transformation checks."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from soromox import LinearlyImplicitEuler
from soromox import model as sm
from soromox.execution import Status, UnsupportedQueryError
from soromox.execution.status import StatusCode
from tests.cases.mechanisms import (
    Arm,
    bending_rod,
    compliant_arm,
    filtered_flexor,
    uniform_rod,
)
from tests.cases.references import arm_at_rest
from tests.execution.mechanical_cases import (
    ROD_DYNAMICS_CASES,
    check_planar_dynamics,
    check_rod_dynamics,
)


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_compiled_arm(solver: str) -> None:
    """Keep shared field derivatives and status available under JIT.

    Args:
        solver: Forward method differentiated through the mass update.
    """
    spec = compliant_arm()
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        run = spec.build().prepare(
            backend="jax",
            device="cpu",
            dtype="float64",
            num_worlds=2,
            forward_dynamics_solver=solver,
        )
        params = run.parameters()
        x = run.state(params)

        def loss(m: jax.Array) -> tuple[jax.Array, Status]:
            """Sum accelerations while retaining diagnostics.

            Args:
                m: Forearm masses in kg, one per world.

            Returns:
                Scalar sum of angular accelerations and per-world status.
            """
            p = params.at[spec.links[-1]].set(mass=m)
            a, status = run.forward_dynamics(
                p, x, external_force=jnp.array([[1.0, 0.0]]), errors="return"
            )
            return a.sum(), status

        gradient, status = jax.jit(jax.grad(loss, has_aux=True))(jnp.array([0.7, 0.9]))
        status.raise_if_failed()
        np.testing.assert_allclose(
            gradient, arm_at_rest(Arm(), [0.7, 0.9])[1].sum(axis=1)
        )


def test_compiled_terms_and_inverse_dynamics() -> None:
    """Differentiate the compensation torque and return all terms through JIT."""
    spec = compliant_arm()
    run = spec.build().prepare(backend="jax", device="cpu", num_worlds=2)
    params = run.parameters()
    state = run.state(params)

    def loss(mass: jax.Array) -> tuple[jax.Array, tuple]:
        """Evaluate the torque needed to hold the elbow still.

        Args:
            mass: One shared forearm mass in kg.

        Returns:
            Total elbow torque in N m, named terms and both diagnostics.
        """
        p = params.at[spec.links[1]].set(mass=mass)
        terms, status = run.dynamics_terms(p, state, errors="return")
        effort, inverse_status = run.inverse_dynamics(
            p, state, jnp.zeros_like(state.v), errors="return"
        )
        return effort[:, 1].sum(), (terms, status, inverse_status)

    grad, (terms, status, inverse_status) = jax.jit(jax.grad(loss, has_aux=True))(
        jnp.array([0.8], dtype=jnp.float32)
    )
    status.raise_if_failed()
    inverse_status.raise_if_failed()
    assert len(jax.tree_util.tree_leaves(terms)) == 4
    np.testing.assert_allclose(terms.gravity_force[:, 1], -0.8 * 9.81 * 0.2, rtol=1e-6)
    np.testing.assert_allclose(grad, [-2 * 9.81 * 0.2], rtol=1e-6)


def test_reject_warp_storage() -> None:
    """Reject each caller buffer explicitly on direct and cached JAX calls.

    Returns:
        None. Check that JAX reports unsupported storage before evaluation.
    """
    runtime = compliant_arm().build().prepare(backend="jax", device="cpu")
    params = runtime.parameters()
    state = runtime.state(params)
    for operation in (runtime.inertia_matrix, runtime.query("inertia_matrix")):
        for name in ("workspace", "out", "status"):
            with pytest.raises(UnsupportedQueryError, match=name):
                operation(params, state, **{name: object()})


def test_serial_material_gradient() -> None:
    """Check shared material and per-world length derivatives of a Legendre mode.

    Returns:
        None. Verify the analytic axial stiffness integral under JIT.
    """
    spec = filtered_flexor().with_actuators()
    rod = spec.root
    model = spec.build(
        spatial_discretization=sm.GVS.legendre(order=2, strain_components=("sigma_x",))
    )
    runtime = model.prepare(backend="jax", device="cpu", num_worlds=2)
    params = runtime.parameters()
    state = runtime.state(params, q=jnp.array([[0.0, 0.0, 0.1]], dtype=jnp.float32))

    def loss(length: jax.Array, modulus: jax.Array) -> jax.Array:
        """Sum the second order restoring effort.

        Args:
            length: Reference lengths in meters.
            modulus: Shared Young modulus in Pa.

        Returns:
            Sum of the degree two generalized forces.
        """
        values = params.at[rod].set(length=length, young_modulus=modulus)
        passive, _ = runtime.passive_force(values, state, errors="return")
        return passive[:, 2].sum()

    lengths = jnp.array([0.15, 0.25], dtype=jnp.float32)
    modulus = jnp.array([2e6], dtype=jnp.float32)
    dl, de = jax.jit(jax.grad(loss, argnums=(0, 1)))(lengths, modulus)
    scale = np.prod(rod.cross_section.dimensions) * 0.1 / 5
    np.testing.assert_allclose(dl, np.full(2, scale * 2e6), rtol=1e-5)
    np.testing.assert_allclose(de, [scale * 0.4], rtol=1e-5)


@pytest.mark.parametrize("solver", ["dense", "recursive"])
@pytest.mark.parametrize("case", ROD_DYNAMICS_CASES)
def test_compiled_rod(case: Callable, solver: str) -> None:
    """Check a compiled solve against the assembled equation.

    Args:
        case: Serial rod model factory.
        solver: Forward dynamics algorithm.
    """
    with jax.enable_x64(True):
        run = case().prepare(
            backend="jax",
            device="cpu",
            num_worlds=2,
            dtype="float64",
            forward_dynamics_solver=solver,
        )
        check_rod_dynamics(run, np.asarray, jax.jit)


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_singular_zero_load(solver: str) -> None:
    """Require positive pivots even when the generalized load vanishes.

    Args:
        solver: Forward method under test.
    """
    model = filtered_flexor().build(
        spatial_discretization=sm.GVS.legendre(order=1, strain_components=("kappa_z",))
    )
    run = model.prepare(
        backend="jax", device="cpu", num_worlds=2, forward_dynamics_solver=solver
    )
    p = (
        run.parameters()
        .at[model.spec.root]
        .set(density=jnp.array([1000.0, 0.0], dtype=jnp.float32))
    )
    a, status = jax.jit(run.forward_dynamics, static_argnames=("errors",))(
        p, run.state(p), errors="return"
    )
    np.testing.assert_array_equal(status.code, [0, StatusCode.SINGULAR])
    assert np.isnan(a[1]).all()


def test_rigid_inertia_scatter_count() -> None:
    """Check that welded rigid links share a batch of scatter operations."""
    counts = []
    for count in (1, 4):
        root = uniform_rod("root", 0.1)
        spec = sm.ModelSpec(root)
        parent = root
        for i in range(count):
            child = uniform_rod(f"rod_{i}", 0.1)
            spec = spec.attach(child, parent=parent.tip)
            parent = child
        flexible = sm.GVS.legendre(order=0, strain_components=("kappa_z",))
        model = spec.build(
            spatial_discretization={
                link: flexible if link is root else sm.GVS.rigid()
                for link in spec.links
            }
        )
        run = model.prepare(backend="jax", device="cpu", num_worlds=2)
        params = run.parameters()
        state = run.state(params)
        graph = jax.make_jaxpr(
            lambda p, x, run=run: run.inertia_matrix(p, x, errors="return")
        )(params, state)
        counts.append(
            sum(e.primitive.name.startswith("scatter") for e in graph.jaxpr.eqns)
        )
    assert counts[0] == counts[1]


@pytest.mark.parametrize("solver", ["dense", "recursive"])
@pytest.mark.parametrize("rolling", [False, True])
def test_planar_dynamics(solver: str, rolling: bool) -> None:
    """Compare planar and spatial dynamics with the selected solver.

    Args:
        solver: Forward dynamics algorithm.
        rolling: Mount on a rotating base when true.
    """
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        check_planar_dynamics(
            lambda m: m.prepare(
                backend="jax",
                device="cpu",
                dtype="float64",
                forward_dynamics_solver=solver,
            ),
            np.asarray,
            rolling=rolling,
        )


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_cubic_chain_precision(solver: str) -> None:
    """Compare FP32 endpoints with FP64 through four spatial cubic links.

    Args:
        solver: Inertia factorization used in both precisions.
    """
    links = [
        sm.LinkSpec(
            f"link{i}",
            length=0.2,
            density=1000.0,
            cross_section=sm.CrossSection.circular(radius=0.015),
            material=sm.IsotropicMaterial(2.5e5, 0.25),
        )
        for i in range(4)
    ]
    spec = sm.ModelSpec(links[0], gravity=(0.0, -9.81, 0.0))
    for parent, child in zip(links[:-1], links[1:], strict=True):
        spec = spec.attach(child, parent=parent.tip)
    model = spec.build(
        spatial_discretization=sm.GVS.legendre(
            order=3, quadrature=sm.GaussLegendre(points=8)
        )
    )
    phase = (
        np.arange(model.num_generalized_velocities)[None, :]
        + np.arange(4)[:, None] * 0.01
    )

    def endpoint(dtype: str) -> np.ndarray:
        """Evaluate identical initial conditions on CPU.

        Args:
            dtype: Floating point precision.

        Returns:
            Terminal velocities in each world.
        """
        run = model.prepare(
            backend="jax",
            device="cpu",
            num_worlds=4,
            dtype=dtype,
            forward_dynamics_solver=solver,
        )
        params = run.parameters()
        state = run.state(
            params,
            q=run.import_arrays((0.0004 * np.cos(phase + 0.2)).astype(dtype)),
            v=run.import_arrays((0.002 * np.sin(phase + 0.5)).astype(dtype)),
        )
        result = run.integrator(LinearlyImplicitEuler(), dt=1e-4).rollout(
            params, state, duration=1e-3
        )
        return np.asarray(result.continuation.state.v)

    with jax.enable_x64(True):
        reference = endpoint("float64")
        difference = endpoint("float32") - reference
    error = np.linalg.norm(difference, axis=1) / np.linalg.norm(reference, axis=1)
    assert np.max(error) < (0.002 if solver == "dense" else 0.0003)


@pytest.mark.parametrize("force", [0.0, 1.0])
def test_dependent_coordinates(force: float) -> None:
    """Distinguish a dependent slider from a nearby nonsingular configuration.

    Args:
        force: Applied hinge torque.
    """
    yaw = sm.JointSpec.revolute("yaw", axis=(0, 0, 1))
    slide = sm.JointSpec.prismatic("slide", axis=(0, 1, 0))
    root = sm.JointSpec.compound("mount", motions=(yaw, slide))
    body = sm.LinkSpec(
        "payload",
        mass=1.0,
        com=(37 / 64, 0.0, 0.0),
        inertia_com=sm.diagonal_inertia(0.0, 0.0, 0.0),
    )
    run = (
        sm.ModelSpec(body, root_joint=root, gravity=(0, 0, 0))
        .build()
        .prepare(
            backend="jax",
            dtype="float32",
            num_worlds=2,
            forward_dynamics_solver="dense",
        )
    )
    params = run.parameters()
    state = run.state(params, q=jnp.array([[0.0, 0.0], [0.0, 0.01]], dtype=jnp.float32))
    load = jnp.array([[force, 0.0]], dtype=jnp.float32)
    acceleration, status = jax.jit(run.forward_dynamics, static_argnames=("errors",))(
        params, state, external_force=load, errors="return"
    )
    np.testing.assert_array_equal(status.code, [StatusCode.SINGULAR, StatusCode.OK])
    assert np.isnan(acceleration[0]).all()
    matrix = run.inertia_matrix(params, state)
    np.testing.assert_allclose(matrix[1] @ acceleration[1], load[0], atol=1e-3)


@pytest.mark.parametrize("floating", [False, True])
def test_coriolis_columns(floating: bool) -> None:
    """Compare analytical columns with the velocity derivative of force.

    Args:
        floating: Include geometric angular velocity at a quaternion root.
    """
    with jax.enable_x64(True):
        link = uniform_rod("rod", 0.25)
        spec = sm.ModelSpec(
            link, root_joint=sm.JointSpec.free() if floating else sm.JointSpec.fixed()
        )
        model = spec.build(
            spatial_discretization=sm.GVS.legendre(
                order=1, strain_components=("kappa_y", "kappa_z", "sigma_x")
            )
        )
        run = model.prepare(backend="jax", dtype="float64")
        params = run.parameters()
        v = jnp.linspace(-0.4, 1.1, model.num_generalized_velocities)[None]
        q = run.retract_configuration(run.state(params).q, 0.5 * v)

        def force(velocity: jax.Array) -> jax.Array:
            """Evaluate Coriolis force at a fixed configuration.

            Args:
                velocity: Generalized velocity in a single world.

            Returns:
                Velocity dependent generalized force.
            """
            return run.coriolis_force(
                params, run.state(params, q=q, v=velocity), errors="return"
            )[0]

        matrix = run.coriolis_matrix(params, run.state(params, q=q, v=v))[0]
        expected = 0.5 * jax.jacfwd(force)(v)[0, :, 0, :]
        np.testing.assert_allclose(matrix, expected, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(matrix @ v[0], force(v)[0], atol=1e-12)


def test_coriolis_matrix_small_velocity() -> None:
    """Preserve linear scaling when the corresponding squared speed underflows."""
    run = bending_rod(rolling=True, order=1).prepare(
        backend="jax", num_worlds=3, dtype="float32"
    )
    params = run.parameters()
    q = jnp.full((3, 3), 0.2, dtype=jnp.float32)
    v = jnp.array([[1.0], [1e-17], [0.0]], dtype=q.dtype) * jnp.ones_like(q)
    matrix = run.coriolis_matrix(params, run.state(params, q=q, v=v))
    assert jnp.linalg.norm(matrix[0]) > 0
    np.testing.assert_allclose(matrix[1] / 1e-17, matrix[0], rtol=1e-5, atol=1e-12)
    np.testing.assert_array_equal(matrix[2], 0)
