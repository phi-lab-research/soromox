"""Planar cell evaluation against spatial JAX mechanics restricted to XY."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from soromox.systems import GVS, FixedBasisStrainParameterization, GVSSegment, JointSpec

from ..conftest import _spatial_link

try:
    import warp as wp
except ImportError:
    pytest.skip("Warp is required for these tests", allow_module_level=True)

from soromox.execution.warp import PlanarGVS, WarpEvaluator
from soromox.execution.warp.rod.cells.grid import GVSCellGrid
from soromox.execution.warp.rod.inverse_dynamics import prepare_inertial_force_and_jvp


@pytest.fixture(scope="module", params=[False, True], ids=["fixed", "floating"])
def view(request):
    """Combine a variable link, a moving joint and a constant link."""
    return _make_view(request.param)


def _make_view(floating, *, coupled=False, components=("kappa_z", "sigma_x")):
    segments = [
        GVSSegment(
            link=_spatial_link(length),
            joint=JointSpec.fixed()
            if i == 0
            else JointSpec.revolute(axis="z", stiffness=[[0.2]], damping=[[0.01]]),
            strain_parameterization=FixedBasisStrainParameterization(
                family="legendre", strain_components=components, order=1 - i
            ),
            num_gauss_points=(7, 5)[i] if coupled else 5,
        )
        for i, length in enumerate((0.25, 0.19))
    ]
    model = GVS.from_segments(
        segments,
        base_pose=jnp.array([0.0, 0.0, jnp.sin(0.63), jnp.cos(0.63), 0.2, 0.4, 0.0]),
        gravity=jnp.array([-0.4, -9.81, 1.5]),
        floating_base=floating,
        scale_rotational_basis_by_length=coupled,
        backend="jax",
    )
    if coupled:
        tip = jnp.eye(6).at[2, 4].set(0.2).at[4, 2].set(0.2)
        tip = tip.at[1, 5].set(-0.2).at[5, 1].set(-0.2)
        model = model.update_link_params(
            tip_inertia=jnp.stack((0.01 * tip, 0.02 * tip))
        )
    return PlanarGVS(model)


def _columns(view):
    if view.floating_base:
        return np.r_[2:5, 6 : view.spatial.num_velocities]
    return np.arange(view.num_velocities)


def _lift(view, q):
    if not view.floating_base:
        return q
    half = q[0] * 0.5
    return jnp.concatenate(
        (jnp.array([0.0, 0.0, jnp.sin(half), jnp.cos(half), q[1], q[2], 0.0]), q[3:])
    )


def _terms(view, q, v):
    cols = _columns(view)
    speed = jnp.zeros(view.spatial.num_velocities).at[cols].set(v)
    matrix, bias, gravity = view.spatial.dynamics_terms(_lift(view, q), speed)
    return matrix[cols][:, cols], bias[cols], gravity[cols]


def _data(view, device, worlds=2, directions=2):
    rng = np.random.default_rng(427)
    return [
        wp.array(rng.normal(scale=0.2, size=(rows, view.num_velocities)), device=device)
        for rows in [worlds] * 3 + [worlds * directions] * 3
    ]


@pytest.mark.parametrize("directions", [1, 2])
def test_dynamics(view, native_warp_device, directions):
    """Check assembly, inertial force and implicit derivatives for two worlds."""
    if directions == 1:
        # Exercise the fused CUDA recurrence with full inertia and padded cells.
        view = _make_view(
            view.floating_base,
            coupled=True,
            components=("kappa_z", "sigma_x", "sigma_y"),
        )
    device = native_warp_device
    dyn = WarpEvaluator(view, device=device, batch_size=2).dynamics()
    q, v, a, dq, dv, da = _data(view, device, directions=directions)
    terms = dyn.evaluate(q, v)
    inverse = dyn.prepare_inverse_dynamics_jvp(
        directions=directions, derivative_method="analytical"
    )
    solve = dyn.prepare_acceleration_jvp(
        directions=directions, derivative_method="analytical"
    )
    f, df = inverse(q, v, a, dq=dq, dv=dv, da=da)
    x, dx = solve(q, v, dq=dq, dv=dv, applied_force=f, dapplied_force=df)
    assert_allclose(x.numpy(), a.numpy(), atol=1e-8)
    assert_allclose(dx.numpy(), da.numpy(), atol=1e-8)

    def effort(q, v, a):
        matrix, bias, gravity = _terms(view, q, v)
        return matrix @ a + bias + gravity

    state = [jnp.asarray(z.numpy()) for z in (q, v, a)]
    expected = jax.vmap(lambda q, v: _terms(view, q, v))(*state[:2])
    for actual, ref in zip(
        (terms.inertia, terms.bias, terms.gravity), expected, strict=True
    ):
        assert_allclose(actual.numpy(), ref, rtol=2e-9, atol=2e-11)
    values, tangents = jax.vmap(lambda *z: jax.jvp(effort, z[:3], z[3:]))(
        *(jnp.repeat(z, directions, axis=0) for z in state),
        *(z.numpy() for z in (dq, dv, da)),
    )
    assert_allclose(f.numpy(), values[::directions], rtol=2e-9, atol=2e-11)
    assert_allclose(df.numpy(), tangents, rtol=2e-9, atol=2e-11)


def test_invalid_plane(make_gvs_model):
    """A spatial rod cannot silently lose an active coordinate."""
    with pytest.raises(ValueError, match="XY plane"):
        PlanarGVS(make_gvs_model("jax"))
    with pytest.raises(ValueError, match="link basis leaves the XY plane"):
        _make_view(False, components=("kappa_y", "sigma_x"))
    with pytest.raises(NotImplementedError, match="fixed strain basis"):
        PlanarGVS(make_gvs_model("jax", strain="sigmoid"))


@pytest.mark.parametrize("planar", [False, True], ids=["spatial", "planar"])
def test_shared_grid(view, planar, native_warp_device, monkeypatch):
    """Each evaluator uploads the model only once across operations."""
    grids = []
    prepare = GVSCellGrid.__post_init__

    def track(grid):
        prepare(grid)
        grids.append(grid)

    monkeypatch.setattr(GVSCellGrid, "__post_init__", track)
    model = view if planar else view.spatial
    rod = WarpEvaluator(model, device=native_warp_device)
    first, second = rod.dynamics(), rod.dynamics()
    first.prepare_inverse_dynamics_jvp(derivative_method="analytical")
    second.prepare_acceleration_jvp(directions=2, derivative_method="analytical")
    assert grids == [rod._cell_grid]
    assert rod._cell_grid.is_planar == planar
    assert first._launch is not second._launch
    if rod.device.is_cuda:
        with pytest.raises(ValueError, match="different device"):
            prepare_inertial_force_and_jvp(rod._cell_grid, 1, "cpu")


def test_unsupported_derivatives(view):
    """Reject unsupported derivatives when preparing the operation."""
    dyn = WarpEvaluator(view, device="cpu").dynamics()
    for operation in (
        dyn.prepare_jvp,
        dyn.prepare_inverse_dynamics_jvp,
        dyn.prepare_acceleration_jvp,
        dyn.prepare_inertia_action_jvp,
        dyn.prepare_kinetic_energy_jvp,
        dyn.prepare_vjp,
    ):
        with pytest.raises(NotImplementedError, match="Planar GVS"):
            operation()
