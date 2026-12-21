"""Compare Warp directional dynamics to ordinary native evaluations."""

import numpy as np
import pytest

try:
    import warp as wp
except ImportError:
    pytest.skip("requires Warp", allow_module_level=True)

from soromox.execution.warp import WarpEvaluator


@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("factory", ["make_gvs_model", "make_pcs_model", "field"])
def test_dynamics_jvp(request, factory, floating, native_warp_device):
    """Check the primal and both state directions, including base rotation."""
    if factory == "field":
        from .gvs.test_strain_parameterization import (
            SigmoidStrainParameterization,
            _model,
        )

        model = _model(
            SigmoidStrainParameterization(strain_components=("kappa_z",)),
            floating=floating,
        )
    elif factory == "make_gvs_model":
        make = request.getfixturevalue(factory)
        model = make("jax", floating_base=floating)
    else:
        model = request.getfixturevalue(factory)("jax")
        if floating:
            model = type(model)(model.params, floating_base=True)
    rng = np.random.default_rng(31)
    q = rng.uniform(-0.2, 0.2, (2, model.num_coordinates))
    if floating:
        q[:, :4] /= np.linalg.norm(q[:, :4], axis=1, keepdims=True)
    v = rng.normal(size=(2, model.num_velocities))
    dq, dv = rng.normal(size=q.shape), rng.normal(size=v.shape)
    dyn = WarpEvaluator(
        model, device=native_warp_device, batch_size=2
    ).prepare_dynamics_terms()

    def array(x):
        return wp.array(x, dtype=wp.float64, device=native_warp_device)

    values, dots = dyn.jvp(*map(array, (q, v, dq, dv)))

    def run(t):
        out = dyn.allocate_outputs()
        dyn.launch(array(q + t * dq), array(v + t * dv), out)
        return out

    eps = 1e-5
    ref, lo, hi = run(0), run(-eps), run(eps)
    for name in ("inertia", "bias", "gravity"):
        np.testing.assert_allclose(
            getattr(values, name).numpy(),
            getattr(ref, name).numpy(),
            rtol=2e-9,
            atol=2e-11,
        )
        expected = (getattr(hi, name).numpy() - getattr(lo, name).numpy()) / (2 * eps)
        np.testing.assert_allclose(
            getattr(dots, name).numpy(), expected, rtol=1e-6, atol=2e-8
        )
    kin = dyn.owner.prepare_kinematics(material_points=[0.0, 0.037, 0.091])
    poses, tangents = kin.jvp(array(q), array(dq))

    def samples(t):
        out = kin.allocate_outputs()
        kin.launch(array(q + t * dq), out)
        return out

    for value, dot, expected, left, right in zip(
        poses, tangents, samples(0), samples(-eps), samples(eps), strict=True
    ):
        np.testing.assert_allclose(value.numpy(), expected.numpy(), atol=2e-10)
        np.testing.assert_allclose(
            dot.numpy(),
            (right.numpy() - left.numpy()) / (2 * eps),
            rtol=1e-6,
            atol=2e-8,
        )


@pytest.mark.parametrize(
    "geometry", ["circular", "rectangular_hollow", "elliptical_hollow", "full"]
)
def test_material_direction(geometry, native_warp_device):
    """Differentiate physical leaves through the prepared dynamics together."""
    from soromox.execution.warp.gvs import GVSDesignParameters

    from .gvs.test_parameters import make_design_model

    model = make_design_model(geometry, True)
    if geometry == "full":
        import jax.numpy as jnp

        model = model.update_link_params(
            sectional_inertia=jnp.asarray(model.inner_mass_matrices),
            tip_inertia=jnp.tile(jnp.eye(6) * 0.01, (model.num_segments, 1, 1)),
        )
    device = native_warp_device
    p = GVSDesignParameters(
        model,
        device=device,
        young_modulus=2.5e5,
        shear_modulus=9e4,
        material_damping=0.02,
    )
    dyn = WarpEvaluator(model, device=device).prepare_dynamics_terms()
    rng = np.random.default_rng(18)

    def array(x):
        return wp.array(x, dtype=wp.float64, device=device)

    q, v = (
        array(rng.uniform(-0.05, 0.05, (1, model.num_coordinates))) for _ in range(2)
    )
    seeds = {
        name: array(getattr(p, name).numpy() * rng.normal(size=getattr(p, name).shape))
        for name in (p.parameter_names if p.full else p.parameter_names[:6])
    }
    primal, dot = dyn.jvp(
        q, v, wp.zeros_like(q), wp.zeros_like(v), parameters=p.prepare_jvp(**seeds)
    )
    with wp.Tape() as tape:
        ref = dyn.record(q, v, parameters=p.prepare())
    adj = {}
    lhs = 0.0
    for name in ("inertia", "bias", "gravity"):
        x = getattr(ref, name)
        np.testing.assert_allclose(
            getattr(primal, name).numpy(), x.numpy(), rtol=1e-9, atol=1e-11
        )
        adj[x] = array(rng.normal(size=x.shape))
        lhs += np.sum(getattr(dot, name).numpy() * adj[x].numpy())
    tape.backward(grads=adj)
    rhs = sum(
        np.sum(getattr(p, name).grad.numpy() * seed.numpy())
        for name, seed in seeds.items()
    )
    np.testing.assert_allclose(lhs, rhs, rtol=1e-8, atol=1e-10)
    with pytest.raises(ValueError, match="direction"):
        p.prepare_jvp(unknown=v)
    with pytest.raises(ValueError, match="contiguous"):
        dyn.jvp(q, v, p.length, v)
