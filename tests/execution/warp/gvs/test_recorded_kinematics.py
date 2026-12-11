"""Retained contact samples share the GVS forward kinematics and native adjoints."""

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp

from soromox.execution.warp.gvs import (
    DifferentiableGVSDynamics,
    DifferentiableGVSDynamicsBatch,
    DifferentiableGVSKinematics,
    DifferentiableGVSKinematicsBatch,
    GVSDesignParameters,
    GVSFloatingOperands,
    GVSOperands,
)


@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("strain", ["linear", "mixed"])
@pytest.mark.parametrize("rest", [False, True])
def test_recorded_samples(make_gvs_model, floating, strain, rest):
    """Check sampled values and derivatives of state and segment lengths.

    Args:
        make_gvs_model: Factory for general-joint, multi-segment rods.
        floating: Whether the model includes a spatial floating base.
        strain: Linear basis or nonlinear native strain field.
        rest: Whether to evaluate zero internal deformation.

    Returns:
        None. Asserts JAX value parity and centered finite-difference gradients.
    """
    model = make_gvs_model("jax", floating_base=floating, strain=strain)
    device = os.environ.get("GVS_AUTODIFF_DEVICE", "cpu")
    rng = np.random.default_rng(27)
    coordinates = (
        np.zeros(model.num_coordinates)
        if rest
        else rng.uniform(-0.025, 0.025, model.num_coordinates)
    )
    if floating:
        coordinates[:4] = [0.1, -0.05, 0.08, 1.0]
        coordinates[:4] /= np.linalg.norm(coordinates[:4])
    q = wp.array(coordinates[None], dtype=wp.float64, device=device, requires_grad=True)
    v = wp.zeros((1, model.num_velocities), dtype=wp.float64, device=device)
    operands = (GVSFloatingOperands if floating else GVSOperands).from_model(
        model, block_dim=1
    )
    evaluator = DifferentiableGVSDynamics(operands, device=device, floating=floating)
    batch = DifferentiableGVSDynamicsBatch([evaluator], retain_kinematics=True)
    lengths = np.asarray(model.segment_lengths)
    samples = np.array(
        [lengths.sum(), 0.37 * lengths.sum(), lengths[0], 0.0, 0.81 * lengths.sum()]
    )
    kinematics = DifferentiableGVSKinematics(model, samples, evaluator)
    parameters = GVSDesignParameters(
        model,
        device=device,
        young_modulus=2.5e5,
        shear_modulus=9e4,
        material_damping=0.02,
    )

    def evaluate():
        """Evaluate retained material samples with current physical leaves.

        Returns:
            Pose and inertial Jacobian arrays for all samples.
        """
        prepared = parameters.prepare()
        terms = batch.evaluate([q], [v], parameters=[prepared])[0]
        return kinematics.evaluate(q, terms[3:], parameters=prepared)

    with wp.Tape() as tape:
        outputs = evaluate()
    reference = jax.vmap(
        lambda s: model.forward_kinematics_and_jacobian_inertialframe(
            jnp.asarray(coordinates), s, backend="jax"
        )
    )(jnp.asarray(samples))
    for actual, expected in zip(outputs, reference, strict=True):
        np.testing.assert_allclose(actual.numpy()[0], expected, rtol=3e-8, atol=2e-9)
    seeds = [rng.normal(size=a.shape) for a in outputs]
    tape.backward(
        grads={
            a: wp.array(seed, dtype=wp.float64, device=device)
            for a, seed in zip(outputs, seeds, strict=True)
        }
    )
    for variable in (q, parameters.length):
        original = variable.numpy().copy()
        direction = rng.normal(size=original.shape)
        analytical = np.sum(variable.grad.numpy() * direction)
        values = []
        for sign in (1, -1):
            variable.assign(original + sign * 1e-6 * direction)
            values.append(
                sum(
                    np.sum(a.numpy() * seed)
                    for a, seed in zip(evaluate(), seeds, strict=True)
                )
            )
        variable.assign(original)
        np.testing.assert_allclose(
            analytical, (values[0] - values[1]) / 2e-6, rtol=3e-5, atol=2e-7
        )


@pytest.mark.parametrize("shared", [False, True])
def test_heterogeneous_recorded_samples(make_gvs_model, shared):
    """Check packed histories and shared or independent geometry gradients.

    Args:
        make_gvs_model: Factory for general-joint models with native strain fields.
        shared: Reuse physical leaves for repeated instances of each model.

    Returns:
        None. Verifies retained values, heterogeneous layouts, and state/length VJPs.
    """
    device = os.environ.get("GVS_AUTODIFF_DEVICE", "cpu")
    models = [
        make_gvs_model("jax"),
        make_gvs_model("jax", floating_base=True, strain="mixed"),
    ]
    models = models + models
    evaluators, kinematics, parameters, q, v = [], [], [], [], []
    rng = np.random.default_rng(57)
    for i, model in enumerate(models):
        coordinates = rng.uniform(-0.02, 0.02, model.num_coordinates)
        if model.floating_base:
            coordinates[:4] = [0.1, -0.05, 0.02, 1.0]
            coordinates[:4] /= np.linalg.norm(coordinates[:4])
        q.append(
            wp.array(
                coordinates[None], dtype=wp.float64, device=device, requires_grad=True
            )
        )
        v.append(wp.zeros((1, model.num_velocities), dtype=wp.float64, device=device))
        operands = (
            GVSFloatingOperands if model.floating_base else GVSOperands
        ).from_model(model, block_dim=1)
        evaluator = DifferentiableGVSDynamics(
            operands, device=device, floating=model.floating_base
        )
        evaluators.append(evaluator)
        samples = np.asarray(model.segment_lengths).sum() * np.linspace(0.0, 1.0, i + 2)
        kinematics.append(DifferentiableGVSKinematics(model, samples, evaluator))
        parameters.append(
            parameters[i - 2]
            if shared and i >= 2
            else GVSDesignParameters(
                model,
                device=device,
                young_modulus=2.5e5,
                shear_modulus=9e4,
                material_damping=0.02,
            )
        )
    dynamics = DifferentiableGVSDynamicsBatch(evaluators, retain_kinematics=True)
    batch = DifferentiableGVSKinematicsBatch(kinematics)

    def evaluate(coordinates):
        """Evaluate fresh retained kinematics with current parameter ownership.

        Args:
            coordinates: Per-rod generalized configurations.

        Returns:
            Flattened pose and Jacobian arrays for all rod instances.
        """
        prepared = [p.prepare() for p in parameters]
        terms = dynamics.evaluate(coordinates, v, parameters=prepared)
        return [
            a
            for row in batch.evaluate(
                coordinates, [t[3:] for t in terms], parameters=prepared
            )
            for a in row
        ]

    with wp.Tape() as tape:
        outputs = evaluate(q)
        originals = [a.numpy().copy() for a in outputs]
        # A second evaluation must neither overwrite the first nor reuse its adjoints.
        other = [wp.array(a.numpy() * 0.9, dtype=wp.float64, device=device) for a in q]
        evaluate(other)
    for a, expected in zip(outputs, originals, strict=True):
        np.testing.assert_array_equal(a.numpy(), expected)
    seeds = [rng.normal(size=a.shape) for a in outputs]
    tape.backward(
        grads={
            a: wp.array(seed, dtype=wp.float64, device=device)
            for a, seed in zip(outputs, seeds, strict=True)
        }
    )
    physical = parameters[:2] if shared else parameters
    for variable in [*q, *(p.length for p in physical)]:
        original = variable.numpy().copy()
        direction = rng.normal(size=original.shape)
        analytical = np.sum(variable.grad.numpy() * direction)
        values = []
        for sign in (1, -1):
            variable.assign(original + sign * 1e-6 * direction)
            values.append(
                sum(
                    np.sum(a.numpy() * seed)
                    for a, seed in zip(evaluate(q), seeds, strict=True)
                )
            )
        variable.assign(original)
        np.testing.assert_allclose(
            analytical, (values[0] - values[1]) / 2e-6, rtol=4e-5, atol=5e-7
        )
