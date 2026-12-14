"""JAX/Warp parity for configuration-dependent GVS strain parameterizations."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gvs_strain_cases import STRAIN_EDGE_CASES, strain_sample_points
from numpy.testing import assert_allclose

from soromox.actuation import ThreadlikeActuator, ThreadlikeRouting
from soromox.systems import (
    GVS,
    FixedBasisStrainParameterization,
    GaussianPulseStrainParameterization,
    GVSSegment,
    IsotropicMaterial,
    JointSpec,
    LinkSpec,
    SigmoidStrainParameterization,
    SumStrainParameterization,
)


def _model(field, *, backend="jax", floating=False, actuators=()):
    return GVS.from_segments(
        [
            GVSSegment(
                joint=JointSpec.fixed(),
                link=LinkSpec.circular(
                    length=0.3,
                    radius=0.02,
                    density=1000.0,
                    reference_strain=[0.02, 0.03, -0.01, 1.0, 0.0, 0.0],
                    material=IsotropicMaterial(
                        young_modulus=2000.0,
                        poisson_ratio=0.3,
                        material_damping_coefficient=0.02,
                    ),
                ),
                strain_parameterization=field,
                num_gauss_points=12,
            )
        ],
        backend=backend,
        floating_base=floating,
        actuators=actuators,
        gravity=jnp.array([0.2, -0.1, -9.81]),
        scale_rotational_basis_by_length=True,
    )


@pytest.mark.parametrize("kind", ["sigmoid", "gaussian", "sum"])
@pytest.mark.parametrize("floating", [False, True])
def test_configuration_dependent_accelerations_and_trajectories_match_jax(
    kind, floating, native_gvs_device
):
    """Compare public dynamics for configuration-dependent strain parameterizations."""
    platform = "gpu" if native_gvs_device.is_cuda else "cpu"
    try:
        device = jax.devices(platform)[0]
    except RuntimeError:
        pytest.skip(f"Public Warp {platform} execution requires a matching JAX device.")
    with jax.default_device(device):
        _check_accelerations_and_trajectories(kind, floating)


def _check_accelerations_and_trajectories(kind, floating):
    field = (
        SigmoidStrainParameterization(strain_components=("kappa_z",))
        if kind == "sigmoid"
        else GaussianPulseStrainParameterization(strain_components=("kappa_z",))
    )
    internal = jnp.array([0.8, 5.0, 0.4])
    if kind == "sum":
        field = SumStrainParameterization(
            FixedBasisStrainParameterization(strain_components=("sigma_x",)), field
        )
        internal = jnp.concatenate((jnp.array([0.02]), internal))
    routing = ThreadlikeRouting.linear(
        intercept=jnp.array([[0.0, 0.01, 0.0]]),
        slope=jnp.array([[0.0, 0.002, 0.001]]),
        start_segment_index=(0,),
        end_segment_index=(0,),
    )
    models = [
        _model(
            field,
            backend=backend,
            floating=floating,
            actuators=ThreadlikeActuator.tendons(routing),
        )
        for backend in ("jax", "warp")
    ]
    reference = models[0]
    q = internal
    if floating:
        q = jnp.concatenate((jnp.array([0.1, -0.2, 0.05, 0.97, 0.1, 0.2, 0.3]), q))
        q = reference.normalize_configuration(q)
    v = jnp.linspace(-0.04, 0.05, reference.num_velocities)
    initial = reference.pack_state(q, v)
    control = jnp.array([0.003])
    external = jnp.linspace(-2e-5, 3e-5, v.size)
    args = (control, external)
    rhs = [
        jax.jit(lambda y, model=model: model.forward_dynamics(0.0, y, args))
        for model in models
    ]
    nq = reference.num_coordinates
    assert float(jnp.linalg.cond(reference.inertia_matrix(q))) < 1e9
    # Confirm the test actually exercises every force contribution.
    for value in (
        reference.elastic_force(q),
        reference.damping_matrix(q) @ v,
        reference.actuation_force(q, control),
        external,
    ):
        assert float(jnp.linalg.norm(value)) > 0
    states = jnp.stack(
        (
            initial,
            reference.pack_state(q, -0.7 * v),
            reference.pack_state(q.at[-1].add(0.03), 1.2 * v),
        )
    )
    positions = states[:, :nq]
    for name in ("elastic_energy", "elastic_force", "damping_matrix"):
        expected_material = jax.jit(jax.vmap(getattr(reference, name)))(positions)
        actual_material = jax.jit(jax.vmap(getattr(models[1], name)))(positions)
        assert_allclose(actual_material, expected_material, rtol=3e-9, atol=3e-11)
        nested_positions = jnp.stack((positions, positions[::-1]))
        nested = jax.jit(jax.vmap(jax.vmap(getattr(models[1], name))))(nested_positions)
        assert_allclose(
            nested,
            jnp.stack((expected_material, expected_material[::-1])),
            rtol=3e-9,
            atol=3e-11,
        )
    expected = jax.jit(jax.vmap(rhs[0]))(states)
    actual = jax.jit(jax.vmap(rhs[1]))(states)
    assert np.isfinite(actual).all()
    assert_allclose(actual, expected, rtol=3e-6, atol=3e-7)
    for model, evaluate, derivative in zip(
        models, rhs, (expected, actual), strict=True
    ):
        for state, result in zip(states, derivative, strict=True):
            position, velocity, _ = model.split_state(state)
            required = reference.inverse_dynamics(position, velocity, result[nq:])
            supplied = reference.actuation_force(position, control, velocity) + external
            assert_allclose(required, supplied, rtol=2e-7, atol=2e-9)
            assert_allclose(evaluate(state), result, rtol=2e-8, atol=2e-9)

    # Identical midpoint steps expose accumulated differences in the public paths.
    # A short interval keeps the strain coordinates identifiable.
    trajectories = []
    dt = 2e-6
    for model, evaluate in zip(models, rhs, strict=True):
        state = initial
        history = [state]
        for _ in range(20):
            midpoint = state + 0.5 * dt * evaluate(state)
            state = state + dt * evaluate(midpoint)
            if floating:
                state = state.at[:nq].set(model.normalize_configuration(state[:nq]))
            history.append(state)
        trajectories.append(jnp.stack(history))
    assert np.isfinite(trajectories[1]).all()
    assert float(jnp.linalg.norm(trajectories[0][-1] - initial)) > 1e-6
    assert_allclose(trajectories[1], trajectories[0], rtol=3e-6, atol=3e-8)


@pytest.mark.parametrize("kind", ["sigmoid", "gaussian"])
@pytest.mark.parametrize("overlapping", [False, True])
def test_degenerate_and_localized_strain_states_match_jax(
    kind, overlapping, native_gvs_device
):
    """Compare strain motion, kinematics, mechanics and recorded state gradients."""
    platform = "gpu" if native_gvs_device.is_cuda else "cpu"
    try:
        query_device = jax.devices(platform)[0]
    except RuntimeError:
        pytest.skip(f"Native {platform} kinematics requires a matching JAX device.")
    # Keep the independent AD reference on CPU; native sampling, mechanics,
    # recorded gradients and kinematics run on the explicitly selected device.
    with jax.default_device(jax.devices("cpu")[0]):
        _check_degenerate_and_localized_strain_states(
            kind, overlapping, native_gvs_device, query_device
        )


def _check_degenerate_and_localized_strain_states(
    kind, overlapping, native_gvs_device, query_device
):
    wp = pytest.importorskip("warp")
    from soromox.execution.warp.gvs import (
        DifferentiableGVSDynamics,
        DifferentiableGVSMaterial,
        GVSKinematicsOperands,
        GVSMaterialOperands,
        GVSOperands,
    )
    from soromox.execution.warp.gvs.kinematics_executor import execute_kinematics
    from soromox.execution.warp.gvs.strain_parameterization import native_strain_data
    from soromox.systems.gvs._constitutive import material_response

    from ._strain_sampling import sample_strain_motion

    child = (
        SigmoidStrainParameterization
        if kind == "sigmoid"
        else GaussianPulseStrainParameterization
    )(strain_components=("kappa_z",))
    field = SumStrainParameterization(child, child) if overlapping else child
    model = _model(field)
    runner = DifferentiableGVSDynamics(
        GVSOperands.from_model(model, block_dim=1), device=native_gvs_device
    )
    material = DifferentiableGVSMaterial(
        GVSMaterialOperands.from_model(model), device=native_gvs_device
    )
    kinematics = GVSKinematicsOperands.from_model(model, block_dim=1)
    native_field = native_strain_data(
        kinematics.strain_parameterization, device=native_gvs_device
    )
    # Tape visits every array member, including this unused local-coordinate map.
    native_field.mapping = wp.empty((0, 0), dtype=wp.int32, device=native_gvs_device)
    kinematics = jax.device_put(kinematics, query_device)
    velocity = jnp.linspace(-0.08, 0.1, field.num_coordinates)
    samples = 0.3 * jnp.array([0.0, 0.04, 0.4, 0.96, 1.0])

    @jax.jit
    def reference(q, v):
        return (
            *model.dynamics_terms(q, v, backend="jax"),
            *(
                material_response(model, q, kind=k)
                for k in ("energy", "force", "damping")
            ),
        )

    pose_reference = jax.jit(
        lambda q: model.forward_kinematics_and_jacobian_inertialframe_abscissa_batched(
            q, samples
        )
    )
    rng = np.random.default_rng(619)
    seeds = jax.tree.map(
        lambda x: jnp.asarray(rng.normal(size=x.shape)),
        reference(jnp.ones_like(velocity), velocity),
    )
    gradient_reference = jax.jit(
        jax.grad(
            lambda q, v: sum(
                jnp.vdot(a, s) for a, s in zip(reference(q, v), seeds, strict=True)
            ),
            argnums=(0, 1),
        )
    )

    @jax.jit
    def sample_reference(q, v, points):
        def at_point(s):
            def increment(q):
                return field.increment(s, q).at[:3].divide(0.3)

            value, rate = jax.jvp(increment, (q,), (v,))
            bias = jax.jvp(lambda q: jax.jvp(increment, (q,), (v,))[1], (q,), (v,))[1]
            return jnp.stack((value, rate, bias))

        return jax.vmap(at_point)(points)

    sample_gradient = jax.jit(
        jax.grad(
            lambda q, v, points, seed: jnp.vdot(sample_reference(q, v, points), seed),
            argnums=(0, 1),
        )
    )
    for name, coordinates in STRAIN_EDGE_CASES:
        if (name == "overlapping") != overlapping:
            continue
        q = jnp.asarray(coordinates * (2 if overlapping else 1))
        qw = wp.array(np.asarray(q)[None], dtype=wp.float64, requires_grad=True)
        vw = wp.array(np.asarray(velocity)[None], dtype=wp.float64, requires_grad=True)
        with wp.Tape() as tape:
            outputs = (*runner.evaluate(qw, vw), *material.evaluate(qw))
        for actual, expected in zip(outputs, reference(q, velocity), strict=True):
            assert actual.device == native_gvs_device
            assert np.isfinite(actual.numpy()).all(), name
            assert_allclose(
                actual.numpy()[0], expected, rtol=3e-8, atol=3e-9, err_msg=name
            )
        tape.backward(
            grads={
                a: wp.array(np.asarray(s)[None], dtype=wp.float64)
                for a, s in zip(outputs, seeds, strict=True)
            }
        )
        for actual, expected in zip(
            (qw.grad, vw.grad), gradient_reference(q, velocity), strict=True
        ):
            assert np.isfinite(actual.numpy()).all(), name
            assert_allclose(
                actual.numpy()[0], expected, rtol=3e-7, atol=3e-8, err_msg=name
            )
        # Resolve the center and flanks explicitly: a narrow Gaussian can vanish
        # at every material quadrature point, making an integral-only check vacuous.
        points = jnp.array(strain_sample_points(coordinates))
        point_array = wp.array(np.asarray(points), dtype=wp.float64)
        motion = wp.empty((5, 3, 6), dtype=wp.float64, requires_grad=True)
        tape.zero()
        with wp.Tape() as sample_tape:
            wp.launch(
                sample_strain_motion,
                dim=5,
                inputs=[native_field, qw, vw, point_array, 0.3, motion],
                device=native_gvs_device,
            )
        assert_allclose(
            motion.numpy(),
            sample_reference(q, velocity, points),
            rtol=3e-9,
            atol=3e-9,
            err_msg=name,
        )
        seed = rng.normal(size=motion.shape)
        sample_tape.backward(grads={motion: wp.array(seed, dtype=wp.float64)})
        for actual, expected in zip(
            (qw.grad, vw.grad), sample_gradient(q, velocity, points, seed), strict=True
        ):
            assert np.isfinite(actual.numpy()).all(), name
            assert_allclose(
                actual.numpy()[0], expected, rtol=3e-7, atol=3e-8, err_msg=name
            )
        # This checks agreement at the same discretization, including partial cells;
        # continuum resolution of narrow pulses is covered by the system tests.
        with jax.default_device(query_device):
            actual_kinematics = execute_kinematics(
                kinematics,
                jax.device_put(q[None], query_device),
                jax.device_put(samples[None], query_device),
                "both",
            )
        for actual, expected in zip(actual_kinematics, pose_reference(q), strict=True):
            assert actual.device == query_device
            assert_allclose(actual[0], expected, rtol=3e-8, atol=3e-9, err_msg=name)
        if name in ("zero_amplitude", "zero_shape", "overlapping"):
            mass = np.asarray(reference(q, velocity)[0])
            assert np.linalg.matrix_rank(mass, tol=1e-12) < q.size
