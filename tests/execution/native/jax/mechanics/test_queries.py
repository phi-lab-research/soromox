"""JAX mechanical reference and transformation checks."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from soromox import model as sm
from soromox.execution import UnsupportedQueryError
from tests.cases.mechanisms import filtered_flexor
from tests.execution.mechanical_cases import (
    check_arm,
    check_rigid_backbone,
    check_rod,
    check_rotary_stage,
    check_serial_frames,
    check_singular,
    check_spatial_refinement,
    check_variable_strain,
)


@pytest.mark.parametrize(
    "case",
    [
        check_arm,
        check_rod,
        check_rotary_stage,
        check_singular,
        check_serial_frames,
        check_variable_strain,
        check_rigid_backbone,
        check_spatial_refinement,
    ],
)
def test_mechanical_reference(case: Callable) -> None:
    """Compare with independent physical calculations in double precision.

    Args:
        case: Reference calculation shared by JAX and Warp.
    """
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        case(
            lambda model: model.prepare(
                backend="jax", device="cpu", dtype="float64", num_worlds=2
            ),
            jnp.asarray,
            np.asarray,
        )


def test_layout_support_is_checked_at_query_binding() -> None:
    """Allow variable strain data while rejecting unsupported mechanics before tracing."""
    spec = filtered_flexor()
    model = spec.build(spatial_discretization=sm.GVS.legendre(order=1))
    run = model.prepare(backend="jax", device="cpu")
    state = run.state(run.parameters())
    assert state.q.shape == (1, model.num_generalized_coordinates)
    assert "constant strain" in run.explain("forward_dynamics")["unsupported"]
    with pytest.raises(UnsupportedQueryError, match="constant strain"):
        run.query("forward_dynamics")
