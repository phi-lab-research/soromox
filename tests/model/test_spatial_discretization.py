"""Check GVS basis choices, cell partitions and link assignments."""

from dataclasses import replace

import numpy as np
import pytest

import soromox.model as smx
from soromox.model import presets
from tests.cases.mechanisms import hinged_rod


def test_plane_is_local_and_explicit() -> None:
    """Constrain local strain support independently of the world mount."""
    spatial = hinged_rod().root
    planar = smx.LinkSpec(
        "planar",
        length=spatial.length,
        density=spatial.density,
        material=spatial.material,
        cross_section=spatial.cross_section,
        strain_plane="xy",
    )
    spec = smx.ModelSpec(planar, root_joint=smx.JointSpec.free())
    choice = smx.GVS.legendre(
        order=0, strain_components=("kappa_z", "sigma_x", "sigma_y")
    )
    model = spec.build(spatial_discretization=choice)
    assert (model.num_generalized_coordinates, model.num_generalized_velocities) == (
        10,
        9,
    )
    for component in ("kappa_x", "kappa_y", "sigma_z"):
        with pytest.raises(ValueError, match="strain_plane"):
            spec.build(
                spatial_discretization=smx.GVS.legendre(
                    order=0, strain_components=(component,)
                )
            )
    full = smx.GVS.legendre(order=0)
    assert (
        replace(spec, root=spatial, root_joint=smx.JointSpec.planar())
        .build(spatial_discretization=full)
        .num_generalized_velocities
        == 9
    )


def test_require_exact_link_coverage() -> None:
    """Reject missing, foreign and mistyped entries before allocating state."""
    spec = hinged_rod()
    rigid = smx.GVS.rigid()
    for incomplete in (None, {}, {spec.root: rigid}):
        with pytest.raises(ValueError, match="distal"):
            spec.build(spatial_discretization=incomplete)
    with pytest.raises(ValueError, match="rod in this model"):
        spec.build(
            spatial_discretization={spec.root: rigid, hinged_rod().links[1]: rigid}
        )
    with pytest.raises(TypeError, match="GVS"):
        spec.build(spatial_discretization={spec.root: None})
    with pytest.raises(TypeError, match="GVS"):
        spec.build(spatial_discretization=[rigid])


@pytest.mark.parametrize(
    "components", [(), ("kappa_z", "kappa_z"), ("twist",), ("sigma_y", "kappa_z")]
)
def test_reject_invalid_components(components: tuple[str, ...]) -> None:
    """Require a nonempty ordered subset of canonical strain components."""
    with pytest.raises(ValueError, match="strain_components"):
        smx.GVS.legendre(order=0, strain_components=components)


def test_invalid_basis_and_partition() -> None:
    """Reject invalid orders, cell counts and unsupported spatial descriptions."""
    for value in (-1, True, 0.5):
        with pytest.raises(ValueError, match="order"):
            smx.GVS.legendre(order=value)
    for value in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="cells"):
            smx.GVS.legendre(order=0, cells=value)
    with pytest.raises(ValueError, match="rigid"):
        smx.GVS(basis=None, cells=2)
    with pytest.raises(TypeError, match="StrainBasis"):
        smx.GVS(basis="linear")
    with pytest.raises(TypeError, match="quadrature"):
        smx.GVS.rigid(quadrature=5)


def test_dependent_polynomial_modes() -> None:
    """Reject dependent polynomial modes."""
    with pytest.raises(ValueError, match="full rank"):
        smx.PolynomialBasis(order=1, name="duplicate", coefficients=((1, 0), (1, 0)))


def test_pendulum_factory() -> None:
    """Build a pendulum with one coordinate per rod."""
    chain = presets.pendulum(lengths=(0.1, 0.2), masses=(1.0, 0.5))
    assert chain.build().num_generalized_velocities == 2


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
