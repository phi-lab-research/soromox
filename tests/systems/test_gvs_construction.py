"""Construction preserves analytical bases and current numeric parameters."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from soromox.systems import GVS, GVSSegment, JointSpec, LinkSpec, StrainBasisSpec
from soromox.systems.gvs.construction import _strain_basis_at_points

jax.config.update("jax_enable_x64", True)


def _segment(basis: StrainBasisSpec, joint: JointSpec) -> GVSSegment:
    """Create a small segment for checking construction against analytic data.

    Args:
        basis: Link strain-basis specification.
        joint: Proximal joint specification.

    Returns:
        A circular segment with five interior quadrature points.
    """
    return GVSSegment(
        link=LinkSpec.circular(
            reference_strain=[0, 0, 0, 1, 0, 0],
            length=0.12,
            radius=0.01,
            density=1000.0,
            young_modulus=2e5,
            shear_modulus=8e4,
            material_damping_coefficient=0.1,
        ),
        joint=joint,
        basis=basis,
        num_gauss_points=5,
    )


def _basis_values(family: str, points: np.ndarray) -> np.ndarray:
    """Evaluate the first three scalar functions of a supported strain basis.

    Args:
        family: One of the six supported GVS strain-basis names.
        points: Normalized material coordinates of shape ``(point_count,)``.

    Returns:
        Independent NumPy reference values of shape ``(point_count, 3)``.
    """
    x = points
    z = 2 * x - 1
    if family == "monomial":
        return np.stack([np.ones_like(x), x, x * x], axis=-1)
    if family == "legendre":
        return np.stack([np.ones_like(x), z, (3 * z * z - 1) / 2], axis=-1)
    if family == "chebyshev":
        return np.stack([np.ones_like(x), z, 2 * z * z - 1], axis=-1)
    if family == "fourier":
        return np.stack(
            [np.ones_like(x), np.cos(2 * np.pi * x), np.sin(2 * np.pi * x)], axis=-1
        )
    distance = x[:, None] - np.array([0.0, 0.5, 1.0])
    if family == "gaussian":
        return np.exp(-((4 * np.sqrt(np.log(2)) * distance) ** 2))
    return 1 / np.sqrt(1 + (4 * np.sqrt(3) * distance) ** 2)


@pytest.mark.parametrize(
    "family", ["monomial", "legendre", "chebyshev", "fourier", "gaussian", "imq"]
)
def test_constructed_bases_match_analytic_values_and_changed_points(family):
    """Check all basis families, Magnus samples, padding, and dynamic points.

    Args:
        family: Strain-basis family selected by pytest.

    Returns:
        None. Assertions compare construction and JVPs with NumPy references.
    """
    basis = StrainBasisSpec(
        type=family,
        strain_selector=[False, True, False, False, False, False],
        basis_order=[0, 1 if family == "fourier" else 2, 0, 0, 0, 0],
    )
    robot = GVS.from_segments([_segment(basis, JointSpec.fixed())], max_dof=5)
    nodes = np.asarray(robot.integration_points[0])
    for actual, points in [
        (robot.B_Xs[0], nodes),
        (robot.B_Z1[0], nodes[:-1] + robot.Z1 * np.diff(nodes)),
        (robot.B_Z2[0], nodes[:-1] + robot.Z2 * np.diff(nodes)),
    ]:
        expected = np.zeros_like(actual)
        expected[:, 1, :3] = _basis_values(family, points)
        assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)
    for shift in (0.0, 0.03):
        points = jnp.asarray([0.13, 0.39, 0.77]) + shift
        values, derivatives = jax.jvp(
            lambda p: _strain_basis_at_points(robot.structure.segments[0].basis, p, 5),
            (points,),
            (jnp.ones_like(points),),
        )
        assert_allclose(
            values[:, 1, :3],
            _basis_values(family, np.asarray(points)),
            rtol=1e-12,
            atol=1e-13,
        )
        h = 1e-6
        expected = (
            _basis_values(family, np.asarray(points) + h)
            - _basis_values(family, np.asarray(points) - h)
        ) / (2 * h)
        assert_allclose(derivatives[:, 1, :3], expected, rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize(
    "joint",
    [
        "fixed",
        "free",
        "spherical",
        "planar",
        "cylindrical",
        "helical",
        "prismatic",
        "revolute",
    ],
)
def test_constructed_joint_basis_matches_spatial_axes(joint):
    """Check static joint dispatch against analytical spatial basis columns.

    Args:
        joint: Joint family selected by pytest; axis y and plane xz are used.

    Returns:
        None. Assertions check joint basis columns and zero padding.
    """
    basis = StrainBasisSpec(
        type="monomial",
        strain_selector=[False, True, False, False, False, False],
        basis_order=[0] * 6,
    )
    spec = JointSpec(type=joint, axis="y", plane="xz", pitch=0.03)
    robot = GVS.from_segments([_segment(basis, spec)], max_dof=6)
    eye = np.eye(6)
    references = {
        "fixed": eye[:, :0],
        "free": eye,
        "spherical": eye[:, :3],
        "planar": eye[:, [1, 3, 5]],
        "cylindrical": eye[:, [1, 4]],
        "helical": (eye[:, 1] + 0.03 * eye[:, 4])[:, None],
        "prismatic": eye[:, [4]],
        "revolute": eye[:, [1]],
    }
    expected = np.zeros((6, 6))
    columns = references[joint]
    expected[:, : columns.shape[1]] = columns
    assert_allclose(robot.B_joint[0], expected, rtol=0, atol=0)
