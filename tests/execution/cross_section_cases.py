"""Independent references for sampled material contours."""

from collections.abc import Callable
from inspect import signature
from typing import Any

import numpy as np
import pytest

from examples.runtime.mechanisms import articulated, bending_rod
from soromox import UnsupportedQueryError
from soromox import model as sm
from soromox.execution.runtime import ModelRuntime


def rod_model(section: sm.CrossSection | sm.CrossSectionProfile) -> sm.Model:
    """Build a straight rod with a specified transverse shape.

    Args:
        section: Physical dimensions in the material yz plane.

    Returns:
        A rod with one bending coordinate.
    """
    rod = sm.LinkSpec(
        "rod",
        length=0.2,
        density=1050.0,
        material=sm.IsotropicMaterial(2e6, 0.45),
        cross_section=section,
    )
    return sm.ModelSpec(rod).build(
        spatial_discretization=sm.GVS.legendre(order=0, strain_components=("kappa_z",))
    )


def check_cross_sections(
    prepare: Callable[[sm.Model, int], ModelRuntime], host: Callable[[Any], np.ndarray]
) -> None:
    """Compare contours with analytical dimensions and sampled poses.

    Args:
        prepare: Bind a model and world count to the selected backend.
        host: Copy a native result to NumPy.

    Returns:
        None. Check projections, edits, validation and pose diagnostics.
    """
    model = bending_rod()
    run = prepare(model, 2)
    params = run.parameters()
    rod = model.spec.root
    state = run.state(params)
    target = rod.frame(fraction=((0.0, 0.5, 1.0),))
    query = run.query("cross_section_contours")
    assert signature(query) == signature(run.cross_section_contours)
    assert query is run.query("cross_section_contours")
    vertices, status = query(params, state, target, points=8, errors="return")
    status.raise_if_failed()
    vertices = host(vertices)
    assert vertices.shape == (2, 3, 8, 3)
    poses = host(run.forward_kinematics(params, state, target))
    np.testing.assert_allclose(vertices.mean(axis=2), poses[:, :, :3, 3], atol=1e-14)
    np.testing.assert_allclose(vertices[:, :, 0, 1], 0.006)
    np.testing.assert_allclose(vertices[:, :, 0, 2], 0.004)
    np.testing.assert_allclose(vertices[:, :, 1, 1], 0.0, atol=1e-14)

    # Reuse the grid with a shared width and a different height and angle per world.
    edited = params.at[rod].set(
        cross_section_height=run.import_arrays(np.array([0.02, 0.04])),
        cross_section_angle=run.import_arrays(np.array([0.0, np.pi / 2])),
    )
    corners = host(run.cross_section_contours(edited, state, target, points=8))
    np.testing.assert_allclose(corners[:, 0, 0, 1:], [[0.01, 0.004], [-0.004, 0.02]])
    with pytest.raises(ValueError, match="points"):
        query(params, state, target, points=6)
    with pytest.raises(ValueError, match="errors"):
        query(params, state, target, errors="ignore")

    circle = sm.CrossSection.circular(radius=0.005)
    ellipse = sm.CrossSection.elliptical(semi_major=0.008, semi_minor=0.003)
    for section, radii in ((circle, [0.005, 0.005]), (ellipse, [0.008, 0.003])):
        model = rod_model(section)
        run = prepare(model, 1)
        params = run.parameters()
        tip = model[model.spec.root].tip
        ring = host(run.cross_section_contours(params, run.state(params), tip))
        assert ring.shape == (1, 32, 3)
        np.testing.assert_allclose(ring[0, :, 0], 0.2)
        np.testing.assert_allclose(ring[0, [0, 8], 1:], np.diag(radii), atol=1e-14)

    model = rod_model(sm.CrossSectionProfile((0, 1), (circle, circle)))
    run = prepare(model, 1)
    params = run.parameters()
    with pytest.raises(UnsupportedQueryError, match="uniform"):
        run.cross_section_contours(params, run.state(params), model.spec.root.tip)

    model = articulated()
    run = prepare(model, 2)
    params = run.parameters()
    state = run.state(params)
    joint = model.spec.joints[-1]
    np.testing.assert_allclose(
        host(run.forward_kinematics(params, state, joint.parent_anchor)),
        host(run.forward_kinematics(params, state, joint.child_anchor)),
    )
    with pytest.raises(UnsupportedQueryError, match="uniform"):
        run.cross_section_contours(params, state, joint.child_anchor)
