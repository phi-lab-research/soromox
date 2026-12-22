"""Verify reference quadrature independently of numerical backends."""

import numpy as np
import pytest

import soromox.model as smx
from tests.cases.mechanisms import hinged_rod


def test_refine_hinged_rod_without_changing_coordinates() -> None:
    """Resolve 30 proximal nodes and five distal nodes at fixed state width."""
    spec = hinged_rod()
    proximal, distal = spec.links
    bend = ("kappa_z",)
    for points, intervals in ((5, 1), (5, 3), (2, 3)):
        rule = smx.GaussLegendre(points=points, intervals=intervals)
        model = spec.build(
            spatial_discretization={
                proximal: smx.GVS.legendre(
                    order=0, cells=2, strain_components=bend, quadrature=rule
                ),
                distal: smx.GVS.legendre(order=1, strain_components=bend),
            }
        )
        first, second = model.link_layouts
        assert (
            model.num_generalized_coordinates,
            model.num_generalized_velocities,
        ) == (5, 5)
        assert first.q == slice(0, 2)
        assert second.q == slice(3, 5)
        assert len(first.quadrature.fractions) == 2 * intervals * points
        assert len(second.quadrature.fractions) == 5
        assert first.quadrature.cell_indices == (0,) * (points * intervals) + (1,) * (
            points * intervals
        )


@pytest.mark.parametrize("points", [1, 2, 3, 5, 8])
def test_physical_moments_and_length_derivative(points: int) -> None:
    """Integrate each monomial through degree 2n−1 on two physical lengths."""
    grid = smx.GaussLegendre(points=points, intervals=2).resolve(
        cells=3, breakpoints=(0.13, 0.91)
    )
    lengths = np.array([[0.2], [1.3]])
    s = lengths * grid.fractions
    weights = lengths * grid.weights
    assert np.all(np.diff(s, axis=1) > 0)
    assert np.all(weights > 0)
    np.testing.assert_allclose(weights.sum(axis=1), lengths[:, 0], rtol=1e-14)
    for degree in range(2 * points):
        moment = (weights * s**degree).sum(axis=1)
        expected = lengths[:, 0] ** (degree + 1) / (degree + 1)
        np.testing.assert_allclose(moment, expected, rtol=1e-14)
        # Differentiate both the node location and the integration measure.
        derivative = (grid.weights * s**degree).sum(axis=1)
        if degree:
            derivative += (weights * degree * s ** (degree - 1) * grid.fractions).sum(
                axis=1
            )
        np.testing.assert_allclose(derivative, lengths[:, 0] ** degree, rtol=1e-14)


def test_split_discontinuous_integrand_without_repartitioning_strain() -> None:
    """Map the entire rule onto both sides of a jump inside a cell."""
    grid = smx.GaussLegendre(points=2).resolve(
        cells=2, breakpoints=(1, 0.5, 0.3, 0.3, 0)
    )
    assert grid.boundaries == (0, 0.3, 0.5, 1)
    assert grid.cell_indices == (0, 0, 0, 0, 1, 1)
    x = np.array(grid.fractions)
    assert all(
        np.count_nonzero((lo < x) & (x < hi)) == 2
        for lo, hi in ((0, 0.3), (0.3, 0.5), (0.5, 1))
    )
    value = np.dot(grid.weights, np.where(x < 0.3, x**3, 2.0))
    assert value == pytest.approx(0.3**4 / 4 + 1.4)


def test_minimum_nodes_per_cell_at_build() -> None:
    """Count intervals within a cell and exclude other cells from the rank test."""
    spec = hinged_rod()
    rule = smx.GaussLegendre(points=2, intervals=2)
    spec.build(
        spatial_discretization=smx.GVS.legendre(order=3, cells=2, quadrature=rule)
    )
    insufficient = smx.GVS.legendre(order=4, cells=2, quadrature=rule)
    with pytest.raises(ValueError, match="nodes per cell"):
        spec.build(spatial_discretization=insufficient)


def test_reject_invalid_counts_and_splits() -> None:
    """Reject ambiguous counts and points outside the reference link."""
    for value in (0, -1, 1.5, True, np.bool_(True)):
        with pytest.raises(ValueError, match="points"):
            smx.GaussLegendre(points=value)
        with pytest.raises(ValueError, match="intervals"):
            smx.GaussLegendre(intervals=value)
        with pytest.raises(ValueError, match="cells"):
            smx.GaussLegendre().resolve(cells=value)
    for split in (-0.1, 1.1, np.inf, np.nan):
        with pytest.raises(ValueError, match="breakpoints"):
            smx.GaussLegendre().resolve(breakpoints=(split,))
