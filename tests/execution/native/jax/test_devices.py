"""Native JAX device selection."""

import os

import jax
import numpy as np
import pytest

import soromox as smx
from soromox import model as sm
from soromox.execution import State
from soromox.execution.jax.devices import configure_workers, select_device
from tests.cases.mechanisms import uniform_rod
from tests.execution.integration_cases import rotor


def test_cpu_selection() -> None:
    """Resolve local indices and leave CPU scheduling to XLA."""
    cpu = select_device("cpu:0", "float32")
    assert cpu == jax.local_devices(backend="cpu")[0]
    with pytest.raises(ValueError, match="Unknown JAX device"):
        select_device(f"cpu:{jax.local_device_count(backend='cpu')}", "float32")
    with pytest.raises(ValueError, match="num_threads"):
        configure_workers(cpu, 4, 2)
    assert configure_workers(cpu, 4, None) == (None, None)


@pytest.fixture
def world_mesh() -> jax.sharding.Mesh:
    """Require a real device boundary for mesh coverage.

    Returns:
        A pair of logical CPU devices with a world axis.
    """
    if jax.local_device_count(backend="cpu") < 2:
        if int(os.environ.get("JAX_NUM_CPU_DEVICES", "1")) >= 2:
            pytest.fail("JAX did not initialize the requested CPU devices")
        pytest.skip("Set JAX_NUM_CPU_DEVICES=2 before initializing JAX")
    return jax.make_mesh((2,), ("world",), devices=jax.local_devices(backend="cpu")[:2])


@pytest.mark.parametrize("worlds", [1, 4, 5])
def test_world_mesh(worlds: int, world_mesh: jax.sharding.Mesh) -> None:
    """Compare endpoints and sensitivities including an uneven final shard.

    Args:
        worlds: Number of independent rotors.
        world_mesh: Two logical CPU devices.
    """
    model = rotor()
    commands = np.arange(worlds, dtype=np.float32)[:, None]

    def evaluate(device: str | jax.sharding.Mesh) -> tuple[np.ndarray, ...]:
        """Run a held input and resume from the returned checkpoint.

        Args:
            device: Single CPU or world mesh.

        Returns:
            State history, resumed velocities and terminal command gradient.
        """
        run = model.prepare(
            backend="jax", device=device, num_worlds=worlds, dtype="float32"
        )
        solver = run.integrator(smx.SemiImplicitEuler(), dt=0.001)
        params = run.parameters()
        initial = run.state(params)
        motor = run.import_arrays(commands)

        def advance(command: jax.Array) -> tuple:
            """Run the compiled plant.

            Args:
                command: One input per world.

            Returns:
                Saved states and diagnostics.
            """
            return solver.rollout(
                params,
                initial,
                run.control(motor=command),
                duration=0.003,
                save_dt=0.001,
                errors="return",
            )

        result, status = advance(motor)
        status.raise_if_failed()
        np.testing.assert_array_equal(status.world_id, np.arange(worlds))
        resumed = solver.resume(
            result.continuation,
            params,
            run.control(motor=run.import_arrays(commands[:1])),
            duration=0.002,
        )
        gradient = jax.jit(
            jax.grad(lambda u: advance(u)[0].continuation.state.v.sum())
        )(motor)
        shared_gradient = jax.jit(
            jax.grad(lambda u: advance(u)[0].continuation.state.v.sum())
        )(motor[:1])
        return tuple(
            map(
                np.asarray,
                (
                    result.state.v,
                    resumed.continuation.state.v,
                    gradient,
                    shared_gradient,
                ),
            )
        )

    for actual, expected in zip(evaluate(world_mesh), evaluate("cpu"), strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-8)


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_mesh_attachments(world_mesh: jax.sharding.Mesh, solver: str) -> None:
    """Keep physical mounts and failures aligned across an uneven partition.

    Args:
        world_mesh: Two logical CPU devices.
        solver: Method used to solve the equations of motion.
    """
    link = uniform_rod("rod", 0.2)
    mount = link.frame(fraction=(0.2, 0.4, 0.6, 0.8, 0.9))
    model = (
        sm.ModelSpec(link, gravity=(0.0, -9.81, 0.0))
        .with_inertias(sm.InertiaSpec("payload", mount, 0.1))
        .build(
            spatial_discretization=sm.GVS.legendre(
                order=0, strain_components=("kappa_z",)
            )
        )
    )

    def evaluate(device: str | jax.sharding.Mesh) -> tuple[np.ndarray, ...]:
        """Collect velocities and diagnostics in caller order.

        Args:
            device: One CPU or the two-device mesh.

        Returns:
            Accepted velocities, status codes and world indices.
        """
        run = model.prepare(
            backend="jax", device=device, num_worlds=5, forward_dynamics_solver=solver
        )
        lengths = np.array([0.18, 0.19, 0.20, 0.21, -0.22], dtype=np.float32)
        params = run.parameters().at[link].set(length=run.import_arrays(lengths))
        state = run.state(params)
        result, status = run.integrator(smx.LinearlyImplicitEuler(), dt=1e-3).rollout(
            params, state, duration=0.002, errors="return"
        )
        return tuple(
            map(np.asarray, (result.continuation.state.v, status.code, status.world_id))
        )

    expected = evaluate("cpu")
    actual = evaluate(world_mesh)
    np.testing.assert_array_equal(actual[2], np.arange(5))
    np.testing.assert_array_equal(np.flatnonzero(actual[1]), [4])
    np.testing.assert_array_equal(actual[1], expected[1])
    np.testing.assert_allclose(actual[0], expected[0], rtol=2e-5, atol=1e-6)


def test_mesh_closure(world_mesh: jax.sharding.Mesh) -> None:
    """Keep distinct pin positions aligned with an unevenly partitioned state.

    Args:
        world_mesh: Two logical CPU devices.
    """
    rod = uniform_rod("rod", 0.2)
    pin = rod.frame(fraction=(0.2, 0.5, 0.9))
    model = (
        sm.ModelSpec(rod, root_joint=sm.JointSpec.free())
        .constrain("pin", sm.world_frame, pin, kind="point")
        .build(spatial_discretization=sm.GVS.rigid())
    )

    def evaluate(device: str | jax.sharding.Mesh) -> np.ndarray:
        """Advance a pinned rigid link.

        Args:
            device: Single CPU or the world mesh.

        Returns:
            Positions and orientations after the last projection.
        """
        run = model.prepare(backend="jax", device=device, num_worlds=3)
        params = run.parameters()
        start = run.state(params)
        result = run.integrator(smx.SemiImplicitEuler(), dt=1e-4).rollout(
            params, start, duration=2e-4
        )
        return np.asarray(result.continuation.state.q)

    expected = evaluate("cpu")
    np.testing.assert_allclose(expected[:, 4], [-0.04, -0.1, -0.18], atol=2e-6)
    np.testing.assert_allclose(evaluate(world_mesh), expected, atol=2e-6)


@pytest.mark.parametrize("solver", ["dense", "recursive"])
@pytest.mark.parametrize("worlds", [4, 5])
def test_compiled_mesh_dynamics(
    solver: str, worlds: int, world_mesh: jax.sharding.Mesh
) -> None:
    """Compare standalone accelerations and gradients for distinct world rows.

    Args:
        solver: Method for the generalized acceleration solve.
        worlds: Even or uneven batch size.
        world_mesh: Two logical CPU devices.
    """
    link = uniform_rod("rod", 0.2)
    model = sm.ModelSpec(link).build(
        spatial_discretization=sm.GVS.legendre(order=1, strain_components=("kappa_z",))
    )

    def evaluate(device: str | jax.sharding.Mesh) -> tuple[jax.Array, ...]:
        """Differentiate the acceleration sum with respect to each configuration.

        Args:
            device: Single CPU or explicit mesh.

        Returns:
            Compiled acceleration and gradient, then eager JVP and gradient.
        """
        run = model.prepare(
            backend="jax",
            device=device,
            num_worlds=worlds,
            dtype="float32",
            forward_dynamics_solver=solver,
        )
        params = run.parameters()
        positions = np.arange(2 * worlds, dtype=np.float32).reshape(worlds, 2) * 1e-3
        state = run.state(params, q=run.import_arrays(positions))

        def acceleration(initial: State) -> jax.Array:
            """Compute accelerations for the batch.

            Args:
                initial: Per-world configuration with shared parameters.

            Returns:
                Generalized accelerations.
            """
            return run.forward_dynamics(params, initial, errors="return")[0]

        result = jax.jit(acceleration)(state)
        if isinstance(device, jax.sharding.Mesh) and worlds % device.size == 0:
            assert result.sharding.spec == jax.sharding.PartitionSpec("world")
        gradient = jax.jit(jax.grad(lambda x: acceleration(x).sum()))(state)
        _, tangent = jax.jvp(acceleration, (state,), (state,))
        eager = jax.grad(lambda x: acceleration(x).sum())(state)
        return result, gradient.q, tangent, eager.q

    for actual, expected in zip(evaluate(world_mesh), evaluate("cpu"), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_spatial_mesh_rollout(world_mesh: jax.sharding.Mesh, solver: str) -> None:
    """Check spatial inertia, integration and a directional derivative across CPUs.

    Args:
        world_mesh: Two logical CPU devices sharing the world axis.
        solver: Factorization for the linearly implicit steps.
    """
    first, second = uniform_rod("first", 0.2), uniform_rod("second", 0.12)
    model = (
        sm.ModelSpec(first)
        .attach(second, parent=first.tip)
        .with_inertias(sm.InertiaSpec("load", second.tip, 0.01, com=(0.01, 0.02, 0.03)))
        .build(
            spatial_discretization=sm.GVS.legendre(
                order=1, strain_components=("kappa_y", "kappa_z")
            )
        )
    )

    def evaluate(device: str | jax.sharding.Mesh) -> tuple:
        """Differentiate an endpoint with respect to its starting coordinates.

        Args:
            device: Single CPU or world mesh.

        Returns:
            Inertia matrices, terminal velocities and their directional derivatives.
        """
        run = model.prepare(
            backend="jax",
            device=device,
            num_worlds=4,
            dtype="float64",
            forward_dynamics_solver=solver,
        )
        params = run.parameters()
        state = run.state(params)
        integrator = run.integrator(smx.LinearlyImplicitEuler(), dt=1e-5)
        q = run.import_arrays(
            np.arange(state.q.size, dtype=np.float64).reshape(state.q.shape) * 0.001
        )

        def simulate(positions: jax.Array) -> tuple[jax.Array, jax.Array]:
            """Return the kinetic form and endpoint.

            Args:
                positions: Initial configuration in each world.

            Returns:
                Inertia matrices and terminal velocities.
            """
            initial = run.state(params, q=positions)
            inertia = run.inertia_matrix(params, initial, errors="return")[0]
            result, _ = integrator.rollout(
                params, initial, duration=2e-5, errors="return"
            )
            return inertia, result.continuation.state.v

        return jax.jit(lambda x: jax.jvp(simulate, (x,), (x,)))(q)

    with jax.enable_x64(True):
        expected = evaluate("cpu")
        actual = evaluate(world_mesh)
    for value, reference in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        assert np.isfinite(value).all()
        assert np.linalg.norm(reference) > 0
        np.testing.assert_allclose(value, reference, rtol=1e-9, atol=1e-11)
