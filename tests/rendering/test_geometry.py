"""Check viewer requirements independently of device and graphics libraries."""

from unittest.mock import Mock

import pytest

from soromox.execution import ModelRuntime, UnsupportedQueryError
from soromox.rendering.geometry import GeometryRequest


def test_layer_dependencies() -> None:
    """Resolve common poses once and identify missing layers before evaluation."""
    runtime = Mock(spec=ModelRuntime)
    queries = GeometryRequest(("centerline", "surface", "joint_frames")).bind(runtime)
    assert tuple(queries) == ("forward_kinematics", "cross_section_contours")
    assert runtime.query.call_count == 2
    runtime.query.return_value.assert_not_called()
    runtime.query.side_effect = UnsupportedQueryError("operation unavailable")
    with pytest.raises(UnsupportedQueryError, match="routes"):
        GeometryRequest(("routes",)).bind(runtime)
    with pytest.raises(ValueError, match="Unknown layer"):
        GeometryRequest(("unknown",)).bind(runtime)
