"""Native material profiles."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from soromox import model as sm
from soromox.execution import UnsupportedQueryError
from tests.cases.mechanisms import filtered_flexor
from tests.execution.constitutive_cases import check_constitutive_terms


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
