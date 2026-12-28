"""World, field, derivative and explicit ownership checks for JAX."""

import gc

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from soromox import model as sm
from soromox.execution import Control, Parameters, State, Status, UnsupportedQueryError
from soromox.execution.jax.operands import can_read_on_host, map_worlds
from tests.cases.mechanisms import filtered_flexor, hinged_rod


def test_inputs_and_shared_gradients() -> None:
    """Differentiate an edit of one shared row and reuse a single trace."""
    spec = filtered_flexor()
    rod = spec.root
    run = spec.build(spatial_discretization=sm.GVS.legendre(order=0)).prepare(
        backend="jax", device="cpu", num_worlds=2
    )
    params = run.parameters()
    state = run.state(params, q=jnp.zeros((1, 6), dtype="float32"))
    control = run.control(flexor=jnp.ones((1, 1), dtype="float32"))
    traces = []

    def loss(
        shared: jax.Array, new: jax.Array, p: Parameters, x: State, u: Control
    ) -> tuple[jax.Array, Status]:
        """Measure sensitivity to shared and per-world densities.

        Args:
            shared: Initial density in kg/m³ for both worlds.
            new: Replacement density in kg/m³ for the second world.
            p: Initial physical parameters.
            x: State with one configuration per world.
            u: Shared control input.

        Returns:
            Sum of weighted densities and a success status for both worlds.
        """
        traces.append(True)
        updated = p.at[rod].set(density=shared)
        updated = updated.at.worlds([1])[rod].set(density=new)
        outputs = map_worlds(
            lambda d, q, c: d * c[0] + q[0], 2, updated[rod].density, x.q, u.u
        )
        return outputs.sum(), run.status()

    calc = jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True))
    for value in (3.0, 4.0):
        (total, status), gradient = calc(
            jnp.array([value], dtype="float32"),
            jnp.array([8.0], dtype="float32"),
            params,
            state,
            control,
        )
        status.raise_if_failed()
        assert total == value + 8
        np.testing.assert_equal(np.asarray(gradient), [[1.0], [1.0]])
    assert len(traces) == 1
    assert state.actuator_state.shape == (2, 1)
    assert control[spec.actuators[0]].u.shape == (1, 1)
    with pytest.raises(RuntimeError, match="outside tracing"):
        jax.jit(lambda s: s.raise_if_failed())(status)


@pytest.mark.parametrize("count", [1, 2])
def test_axes_and_selected_updates(count: int) -> None:
    """Keep entity, sample and world dimensions distinct.

    Args:
        count: Number of homogeneous worlds.
    """
    spec = hinged_rod()
    a, b = spec.links
    m = spec.build(
        spatial_discretization=sm.GVS.legendre(order=0, strain_components=("kappa_z",))
    )
    r = m.prepare(backend="jax", num_worlds=count)
    p = r.parameters().at[b].set(length=jnp.ones(count, dtype="float32"))
    assert p[a].length.shape == (1,)
    assert p[a,].length.shape == (1, 1)
    assert p[a, b].length.shape == (count, 2)
    x = r.state(p).at[b, a].set(q=jnp.array([[2, 3]], dtype="float32"))
    np.testing.assert_equal(np.asarray(x[a:b].q), [[3, 0, 2]] * count)
    assert r.control().u.shape == (count, 0)
    assert r.frame_samples(a.frame(s=[0.1] * count)).shape == (count,)
    assert r.frame_samples(a.frame(fraction=[[0.0, 1.0]])).shape == (count, 2)
    with pytest.raises(ValueError):
        p.at[a].set(length=jnp.ones((1, 1), dtype="float32"))
    with pytest.raises(TypeError, match="density"):
        p.at[a].set(density=np.ones(count))
    with pytest.raises(ValueError):
        p.at[b].set(cross_section_height=jnp.ones(1, dtype="float32"))


def test_import_and_lifetime() -> None:
    """Alias only on request and keep the producer alive."""
    r = (
        filtered_flexor()
        .build(spatial_discretization=sm.GVS.rigid())
        .prepare(backend="jax", device="cpu")
    )
    src = jnp.asarray([1.0], dtype="float32", device=r.device)
    alias = r.import_arrays({"x": [src]}, copy=False)["x"][0]
    copied = r.import_arrays(src)
    assert (
        alias.unsafe_buffer_pointer()
        == src.unsafe_buffer_pointer()
        != copied.unsafe_buffer_pointer()
    )
    del src
    gc.collect()
    assert alias[0] == copied[0] == 1.0
    with pytest.raises(ValueError, match="bad"):
        r.import_arrays({"bad": jnp.array([1], dtype="int32")})


def test_host_access_during_tracing() -> None:
    """Detect traced array operands independently of the calling operation."""
    values = jnp.arange(3)
    assert can_read_on_host(values)
    assert not jax.jit(can_read_on_host)(values)


def test_reject_model_replacement() -> None:
    """Reject replacement before consuming a homogeneous JAX runtime."""
    model = filtered_flexor().build(spatial_discretization=sm.GVS.legendre(order=0))
    run = model.prepare(backend="jax", device="cpu")
    params = run.parameters()
    with pytest.raises(UnsupportedQueryError, match="Warp"):
        run.replace_world_models({0: model}, params, run.state(params), run.control())
    assert run.state(params).q.shape[0] == 1
