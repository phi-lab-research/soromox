"""Material point validation for prepared Warp evaluators."""

import numpy as np
import pytest

pytest.importorskip("warp")

from soromox.execution.warp.common.buffers import material_points


@pytest.mark.parametrize(("length", "count"), [(0.1, 8), (0.12, 16)])
def test_material_points_at_rounded_tip(length, count):
    """Accept the same tip computed with different orders of addition.

    Args:
        length: Length of one link in meters.
        count: Number of identical links.

    Returns:
        None. Checks the clamped endpoint and rejects distances beyond roundoff.
    """
    links = np.full(count, length)
    tip = np.sum(links)
    last_node = np.cumsum(links)[-1]
    upper = max(tip, last_node, np.nextafter(tip, np.inf))
    lower = min(tip, last_node)
    np.testing.assert_array_equal(material_points([0.0, upper], lower), [0.0, lower])
    with pytest.raises(ValueError, match="inside the reference rod"):
        material_points([upper + 1e-10], lower)
