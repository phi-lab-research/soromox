"""Validate user modes and polynomial transformations."""

import numpy as np
import pytest

import soromox.model as smx


def test_dependent_polynomial_modes() -> None:
    """Reject dependent polynomial modes."""
    with pytest.raises(ValueError, match="full rank"):
        smx.PolynomialBasis(order=1, name="duplicate", coefficients=((1, 0), (1, 0)))


def test_interpolated_modes() -> None:
    """Lower custom functions once and validate independent reduced rows."""
    basis = smx.PolynomialBasis.interpolate(
        lambda x: np.sin(x[:, None]),
        order=3,
        name="sine",
        strain_components=("kappa_z",),
    )
    assert isinstance(basis, smx.StrainBasis)
    assert not isinstance(basis, smx.LegendreBasis)
    nodes, _ = np.polynomial.legendre.leggauss(4)
    np.testing.assert_allclose(basis.sample(nodes)[:, 0], np.sin(nodes))
    assert smx.GVS(basis=basis).num_coordinates == 1


def test_custom_sample_validation() -> None:
    """Reject missing mode axes and nonfinite values before device upload."""

    class InvalidBasis(smx.StrainBasis):
        """Return invalid samples with a valid mode count."""

        @property
        def num_modes(self) -> int:
            """Return a single mode."""
            return 1

        def sample(self, coordinates: np.ndarray) -> np.ndarray:
            """Return a malformed vector or a nonfinite matrix.

            Args:
                coordinates: Local cell coordinates.

            Returns:
                Invalid samples for the validation cases.
            """
            if len(coordinates) == 1:
                return coordinates
            return np.full((len(coordinates), 1), np.nan)

    for size in (1, 2):
        with pytest.raises(ValueError, match="finite basis samples"):
            InvalidBasis().tabulate(np.zeros(size))
