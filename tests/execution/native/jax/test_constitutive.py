"""Native material profiles."""

from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from soromox import model as sm
from soromox.execution import UnsupportedQueryError
from soromox.execution.jax.mechanics.assembly import assemble
from soromox.execution.mechanics import layout
from tests.cases.mechanisms import filtered_flexor
from tests.execution.constitutive_cases import (
    check_constitutive_terms,
    check_custom_modes,
    check_mixed_modes,
    check_passive_materials,
    check_sectional_laws,
    check_static_balance,
)


def test_constitutive_terms() -> None:
    """Exercise JAX strain, stiffness and energy queries."""
    with jax.enable_x64(True):
        check_constitutive_terms("jax", "cpu", np.asarray)


def test_mechanical_storage_and_strain() -> None:
    """Check compiled strain grids and reject all three Warp buffer arguments.

    Returns:
        None. Verify per-world material locations and direct and cached bindings.
    """
    spec = filtered_flexor()
    model = spec.build(
        spatial_discretization=sm.GVS.legendre(order=1, strain_components=("sigma_x",))
    )
    run = model.prepare(backend="jax", device="cpu", num_worlds=2)
    params = run.parameters()
    state = run.state(params, q=jnp.array([[0.1, 0.2]], dtype=jnp.float32))
    target = spec.root.frame(fraction=[0.0, 1.0])
    value, status = jax.jit(lambda p, x: run.strain(p, x, target, errors="return"))(
        params, state
    )
    status.raise_if_failed()
    np.testing.assert_allclose(value[:, 3], [0.9, 1.3], rtol=1e-6)
    for name in ("strain", "stiffness_matrix", "damping_force", "total_energy"):
        args = (target,) if name == "strain" else ()
        for op in (getattr(run, name), run.query(name)):
            for option in ("workspace", "out", "status"):
                with pytest.raises(UnsupportedQueryError, match=option):
                    op(params, state, *args, **{option: object()})


def test_energy_dispatch() -> None:
    """Reject unknown energy names and avoid building all motion columns.

    Returns:
        None. Verify explicit selection of scalar energy components.
    """
    model = filtered_flexor().build(
        spatial_discretization=sm.GVS.legendre(order=0, strain_components=("sigma_x",))
    )
    dynamics_layout = layout.build_dynamics_layout(model, 1)
    row = jnp.zeros(1)
    with pytest.raises(UnsupportedQueryError, match="unknown_energy"):
        assemble(dynamics_layout, "unknown_energy", row, row, row, row)
    run = model.prepare(backend="jax", device="cpu")
    params = run.parameters()
    state = run.state(params)
    with patch.object(jax, "jacfwd", side_effect=AssertionError("full Jacobian")):
        for query in (run.gravitational_energy, run.kinetic_energy, run.total_energy):
            assert jnp.isfinite(query(params, state)).all()


def test_static_balance() -> None:
    """Check user modes and static compensation on JAX."""
    with jax.enable_x64(True):
        check_static_balance("jax", "cpu", np.asarray)


def test_custom_modes() -> None:
    """Integrate an axial cosine mode on JAX."""
    with jax.enable_x64(True):
        check_custom_modes("jax", "cpu", np.asarray)


def test_mixed_modes() -> None:
    """Check mixed strain families and length derivatives on JAX."""
    with jax.enable_x64(True):
        check_mixed_modes("jax", "cpu", np.asarray)


def test_sectional_laws() -> None:
    """Check geometric and calibrated rod stiffness on JAX."""
    with jax.enable_x64(True):
        check_sectional_laws("jax", "cpu", np.asarray)


def test_passive_materials() -> None:
    """Check material effort, energy and implicit dynamics on JAX."""
    with jax.enable_x64(True):
        check_passive_materials("jax", "cpu", np.asarray)
