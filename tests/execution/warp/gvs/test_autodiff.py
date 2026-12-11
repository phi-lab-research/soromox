"""Check native Warp adjoints against finite differences of the GVS equations."""

import os

import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp
from numpy.testing import assert_allclose

from soromox.execution.warp.gvs import (
    DifferentiableGVSDynamics,
    GVSFloatingOperands,
    GVSOperands,
)


@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("full", [False, True])
def test_dynamics_native_gradients(make_gvs_model, floating, full):
    """Check dynamics values and native adjoints across retained evaluations.

    Args:
        make_gvs_model (Callable): Fixture constructing a general-joint GVS model.
        floating (bool): Whether to include a spatial floating base.
        full (bool): Whether to use full rather than diagonal sectional inertia.

    Returns:
        result (None): Asserts JAX value parity and directional finite-difference gradients.
    """
    model = make_gvs_model("jax", floating_base=floating)
    if full:
        model = model.update_link_params(
            sectional_inertia=model.inner_mass_matrices[:, 0]
        )
    device = os.environ.get("GVS_AUTODIFF_DEVICE", "cpu")
    operands = (GVSFloatingOperands if floating else GVSOperands).from_model(
        model, block_dim=1
    )
    evaluator = DifferentiableGVSDynamics(operands, device=device, floating=floating)
    rng = np.random.default_rng(42)
    q = rng.uniform(-0.03, 0.03, model.num_coordinates)
    if floating:
        q[:4] = [0.1, -0.2, 0.05, 1.0]
        q[:4] /= np.linalg.norm(q[:4])
    v = rng.uniform(-0.1, 0.1, model.num_velocities)
    inputs = [
        wp.array(x[None], dtype=wp.float64, device=device, requires_grad=True)
        for x in (q, v)
    ]
    with wp.Tape() as tape:
        outputs = evaluator.evaluate(*inputs)
        # A second evaluation on the same Tape must retain the first call's
        # intermediates, including when its own outputs receive no seed.
        evaluator.evaluate(
            wp.array((0.9 * q)[None], dtype=wp.float64, device=device),
            wp.array((1.3 * v)[None], dtype=wp.float64, device=device),
        )
    expected = model.dynamics_terms(jnp.asarray(q), jnp.asarray(v), backend="jax")
    for actual, reference in zip(outputs, expected, strict=True):
        assert_allclose(actual.numpy()[0], reference, rtol=2e-8, atol=2e-10)
    seeds = [rng.normal(size=o.shape) for o in outputs]
    tape.backward(
        grads={
            o: wp.array(s, dtype=wp.float64, device=device)
            for o, s in zip(outputs, seeds, strict=True)
        }
    )
    for variable in inputs:
        original = variable.numpy().copy()
        direction = rng.normal(size=original.shape)
        analytical = np.sum(variable.grad.numpy() * direction)
        values = []
        for sign in (-1, 1):
            variable.assign(original + sign * 1e-6 * direction)
            values.append(
                sum(
                    np.sum(o.numpy() * s)
                    for o, s in zip(evaluator.evaluate(*inputs), seeds, strict=True)
                )
            )
        variable.assign(original)
        assert_allclose(
            analytical, (values[1] - values[0]) / 2e-6, rtol=2e-5, atol=2e-8
        )


@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("heterogeneous", [False, True])
def test_threadlike_gradients(make_gvs_model, floating, heterogeneous):
    """Check native threadlike force gradients for mixed coordinate layouts.

    Args:
        make_gvs_model (Callable): Fixture used to construct the underlying GVS topology.
        floating (bool): Whether configuration includes a spatial floating base.
        heterogeneous (bool): Whether to use different joint and padded link coordinate
            layouts.

    Returns:
        result (None): Asserts native configuration and command gradients against finite
            differences.
    """
    from soromox.actuation import ThreadlikeActuator
    from soromox.execution.warp.gvs import (
        DifferentiableGVSThreadlike,
        GVSThreadlikeOperands,
    )
    from soromox.systems import GVS

    from ..actuation.test_threadlike import _build_system, _routing

    # Mixed joints and unequal local coordinate counts exercise padding and
    # the mapping from segment-local force contributions to global coordinates.
    fixed = make_gvs_model("jax") if heterogeneous else _build_system("gvs", 2, 4)
    actuators = (
        ThreadlikeActuator.tendons(_routing(fixed.num_segments, 4, planar=False))
        if heterogeneous
        else fixed.actuators
    )
    model = GVS(
        params=fixed.params,
        structure=fixed.structure,
        actuators=actuators,
        floating_base=floating,
        backend="jax",
    )
    device = os.environ.get("GVS_AUTODIFF_DEVICE", "cpu")
    evaluator = DifferentiableGVSThreadlike(
        GVSThreadlikeOperands.from_model(model), device=device, floating=floating
    )
    q = np.linspace(-0.03, 0.03, model.num_coordinates)
    if floating:
        q[:7] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    u = np.linspace(0.1, 0.4, model.num_actuators)
    inputs = [
        wp.array(x[None], dtype=wp.float64, device=device, requires_grad=True)
        for x in (q, u)
    ]
    with wp.Tape() as tape:
        force = evaluator.evaluate(*inputs)
    expected = model.actuation_force(jnp.asarray(q), jnp.asarray(u), backend="jax")
    assert_allclose(
        force.numpy()[0], expected[model.num_base_velocities :], rtol=1e-10, atol=1e-12
    )
    seed = np.random.default_rng(123).normal(size=force.shape)
    tape.backward(grads={force: wp.array(seed, dtype=wp.float64, device=device)})
    for variable in inputs:
        original = variable.numpy().copy()
        gradient = variable.grad.numpy().copy()
        for i in range(original.shape[1]):
            values = []
            for sign in (-1, 1):
                x = original.copy()
                x[0, i] += sign * 1e-6
                variable.assign(x)
                values.append(np.sum(evaluator.evaluate(*inputs).numpy() * seed))
            variable.assign(original)
            assert_allclose(
                gradient[0, i], (values[1] - values[0]) / 2e-6, rtol=2e-5, atol=1e-9
            )
