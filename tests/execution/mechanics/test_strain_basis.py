"""Check strain sampling and compact layouts for mixed link families."""

import numpy as np
import pytest

from soromox import model as sm
from soromox.execution.mechanics import traversal
from soromox.execution.mechanics.strain import strain_map
from soromox.execution.queries import UnsupportedQueryError
from tests.cases.mechanisms import CosineBasis, filtered_flexor, hinged_rod


def test_custom_strain_sampling() -> None:
    """Sample an independent family directly at fractional material locations."""

    rod = filtered_flexor().with_actuators()
    basis = CosineBasis(strain_components=("kappa_z",))
    model = rod.build(spatial_discretization=sm.GVS(basis=basis))
    target = rod.root.frame(fraction=((0.0, 0.5, 1.0),))
    sampled = strain_map(model, target, 1)
    np.testing.assert_allclose(sampled.basis[0, :, 2, 0], np.cos([-1.0, 0.0, 1.0]))
    path = traversal.kinematics(model, 1, target)
    assert path.strain_basis.samples.shape[1] > 0
    shared = traversal.kinematics(model, 16, rod.root.tip)
    assert shared.strain_basis.samples.shape[0] == 1
    split = traversal.kinematics(model, 2, rod.root.frame(fraction=(0.25, 0.75)))
    assert split.strain_basis.samples.shape[0] == 2
    assert path.strain_basis.coefficients.size == 0
    with pytest.raises(UnsupportedQueryError, match="fractional"):
        traversal.kinematics(model, 1, rod.root.frame(s=0.05))


def test_legendre_mode_order() -> None:
    """Share untransformed modes and retain unequal component widths."""
    rod = filtered_flexor().with_actuators()
    modes = sm.LegendreBasis(
        order=1, strain_components=("kappa_z", "sigma_x"), mode_counts=(1, 2)
    )
    model = rod.build(spatial_discretization=sm.GVS(basis=modes))
    path = traversal.kinematics(model, 1, rod.root.tip)
    np.testing.assert_array_equal(
        path.strain_basis.coefficients, [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    )
    full = rod.build(
        spatial_discretization=sm.GVS.legendre(
            order=1, strain_components=("kappa_z", "sigma_x")
        )
    )
    assert (
        traversal.kinematics(full, 1, rod.root.tip).strain_basis.coefficients.size == 0
    )


def test_shared_transform() -> None:
    """Reuse a transformation across links and omit it for an unrelated target."""
    spec = hinged_rod()
    ramp = sm.PolynomialBasis(
        order=1, name="ramp", coefficients=((0.5, 0.5),), strain_components=("kappa_z",)
    )
    choice = sm.GVS(basis=ramp, cells=2)
    model = spec.build(spatial_discretization=choice)
    path = traversal.kinematics(model, 3, spec.links[1].tip)
    np.testing.assert_array_equal(path.strain_basis.coefficients, [[0.5, 0.5]])
    assert path.strain_basis.samples.size == 0
    rows = path.steps[path.steps[:, traversal.KIND] == traversal.BACKBONE]
    np.testing.assert_array_equal(rows[:, traversal.COEFFICIENT_START], 0)
    proximal, distal = spec.links
    model = spec.build(
        spatial_discretization={
            proximal: sm.GVS.legendre(order=0),
            distal: choice,
        }
    )
    assert (
        traversal.kinematics(model, 1, proximal.tip).strain_basis.coefficients.size == 0
    )


def test_variable_strain_flag() -> None:
    """Distinguish two constant cells from a single spatially varying mode."""
    spec = hinged_rod()
    proximal, distal = spec.links
    model = spec.build(
        spatial_discretization={
            proximal: sm.GVS.legendre(order=0, cells=2, strain_components=("kappa_z",)),
            distal: sm.GVS(basis=CosineBasis(strain_components=("kappa_z",))),
        }
    )
    path = traversal.kinematics(model, 1, distal.tip)
    rows = path.steps[path.steps[:, traversal.KIND] == traversal.BACKBONE]
    flags = rows[:, traversal.IS_VARIABLE_STRAIN]
    assert len(flags) > 2
    np.testing.assert_array_equal(flags[:2], 0)
    np.testing.assert_array_equal(flags[2:], 1)


def test_cell_boundaries() -> None:
    """Select the right cell at interior boundaries and the last cell at the tip."""
    spec = filtered_flexor()
    choice = sm.GVS.legendre(order=1, cells=2, strain_components=("sigma_x",))
    model = spec.build(spatial_discretization=choice)
    target = spec.root.frame(fraction=((0.0, 0.5, 1.0),))
    weights = strain_map(model, target, 1).basis
    np.testing.assert_array_equal(
        weights[0, :, 3], [[1, -1, 0, 0], [0, 0, 1, -1], [0, 0, 1, 1]]
    )


def test_shared_polynomial_samples() -> None:
    """Tabulate shared fractional sites and keep length dependent sites dynamic."""
    spec = filtered_flexor().with_actuators()
    model = spec.build(
        spatial_discretization=sm.GVS.legendre(order=1, strain_components=("kappa_z",))
    )
    builder = traversal.Builder(model, 5)
    tip = builder.frame(spec.root.tip)
    metric = builder.frame(spec.root.frame(s=0.04))
    path = builder.finish([tip, metric], sample_polynomials=True)
    steps = path.steps
    active = steps[:, traversal.KIND] == traversal.BACKBONE
    fixed = active & (steps[:, traversal.IS_ABSOLUTE_ABSCISSA] == 0)
    dynamic = active & ~fixed
    assert fixed.any() and dynamic.any()
    assert np.all(steps[dynamic, traversal.SAMPLE_START] == -1)
    starts = steps[fixed, traversal.SAMPLE_START].astype(int)
    assert np.all(starts >= 0)
    assert path.strain_basis.samples.shape == (1, 2 * len(starts), 3)
    values = path.strain_basis.samples[0, starts + 1, traversal.END]
    np.testing.assert_allclose(values, 2 * steps[fixed, traversal.UPPER] - 1)
