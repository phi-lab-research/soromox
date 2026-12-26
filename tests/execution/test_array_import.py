"""Verify explicit array exchange between numerical backends."""

import numpy as np
import pytest
import warp as wp

from soromox import model as sm
from tests.cases.mechanisms import filtered_flexor


def test_import_warp_array() -> None:
    """Require explicit conversion when the producer is Warp."""
    r = (
        filtered_flexor()
        .build(spatial_discretization=sm.GVS.rigid())
        .prepare(backend="jax", device="cpu")
    )
    foreign = wp.ones(2, dtype=wp.float32, device="cpu")
    with pytest.raises(TypeError, match="JAX"):
        r.parameters().at[r.models[0].spec.root].set(length=foreign)
    np.testing.assert_equal(np.asarray(r.import_arrays(foreign)), [1, 1])
