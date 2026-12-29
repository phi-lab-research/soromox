"""Check reusable numeric and symbolic operations without a model or a tape."""

import numpy as np
import pytest

from soromox.execution.warp.math.expressions import ExpressionGraph, cross, exp_se3
from soromox.execution.warp.math.expressions.spatial import log_so3
from tests.execution.math_cases import TWISTS


def test_numeric_exponential() -> None:
    """Check a finite screw motion and pure translation."""
    angle = np.pi / 2
    pose = exp_se3(np.array([0.0, 0.0, angle, angle, 0.0, 0.0]))
    np.testing.assert_allclose(
        np.asarray(pose, float),
        [[0, -1, 0, 1], [1, 0, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]],
        atol=1e-14,
    )
    translation = exp_se3(np.array([0.0, 0.0, 0.0, 1.0, 2.0, 3.0]))
    np.testing.assert_array_equal(translation[:3, 3], [1, 2, 3])


def test_expression_graph() -> None:
    """Check input order, unused inputs and graph ownership."""
    graph = ExpressionGraph()
    vector = graph.input(np.empty((4, 3)))
    result = cross(vector, np.array([0.0, 0.0, 1.0]))
    direction = graph.jvp(vector, result, tangent=[2.0, 3.0, 4.0])
    np.testing.assert_array_equal(direction, [3.0, -2.0, 0.0])
    foreign = ExpressionGraph().scalar(1)
    with pytest.raises(ValueError, match="different graphs"):
        vector[0] + foreign


def test_rotation_logarithm() -> None:
    """Invert the rotation of a screw motion below the half turn."""
    for twist in TWISTS[:-1]:
        rotation = exp_se3(twist)[:3, :3]
        np.testing.assert_allclose(
            np.asarray(log_so3(rotation), float), twist[:3], atol=2e-14, rtol=0
        )
