"""Common checks of device geometry and grouped query results."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from examples.runtime.mechanisms import articulated, bending_rod
from soromox import UnsupportedQueryError
from soromox.execution.runtime import ModelRuntime
from soromox.model import Model
from soromox.rendering.geometry import GeometryRequest


def check_geometry(
    prepare: Callable[[Model, int], ModelRuntime], host: Callable[[Any], np.ndarray]
) -> None:
    """Check sampled positions, cross section contours and joint frames.

    Args:
        prepare: Bind a model and world count to the selected backend.
        host: Copy a native result to NumPy.

    Returns:
        None. Compare contour centers and corners with material frame poses.
    """
    for count in (1, 2):
        for build in (bending_rod, articulated):
            model = build()
            run = prepare(model, count)
            params = run.parameters()
            state = run.state(params)
            with pytest.raises(UnsupportedQueryError, match="routes"):
                GeometryRequest(("routes",)).bind(run)
            if build is bending_rod:
                target = model.spec.root.frame(fraction=((0.0, 0.5, 1.0),))
                ops = GeometryRequest(("surface",)).bind(run)
                vertices = host(
                    ops["section_contours"](params, state, target, points=4)
                )
                poses = host(ops["forward_kinematics"](params, state, target))
                np.testing.assert_allclose(vertices.mean(axis=2), poses[:, :, :3, 3])
                np.testing.assert_allclose(vertices[:, :, 0, 1], 0.006)
                np.testing.assert_allclose(vertices[:, :, 0, 2], 0.004)
            else:
                joint = model.spec.joints[-1]
                op = GeometryRequest(("joint_frames",)).bind(run)["forward_kinematics"]
                np.testing.assert_allclose(
                    host(op(params, state, joint.parent_anchor)),
                    host(op(params, state, joint.child_anchor)),
                )
