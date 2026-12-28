"""Prepare link modes and share their evaluation across mechanics and routing."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from ... import model as sm


@dataclass(frozen=True, slots=True)
class StrainBasisLayout:
    """Resolve one link's mode order and evaluation strategy.

    Args:
        basis: Mathematical modes shared by the link's cells.
        cells: Number of independently parameterized cells.
        components: Strain axis of each local coordinate.
        mode_indices: Scalar mode of each local coordinate.
    """

    basis: sm.StrainBasis
    cells: int
    components: tuple[int, ...]
    mode_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PolynomialBasisLayout(StrainBasisLayout):
    """Use the polynomial degree and optional change of basis at runtime.

    Args:
        basis: Elementary polynomials or linear combinations of them.
        cells: Number of independently parameterized cells.
        components: Strain axis of each local coordinate.
        mode_indices: Scalar mode of each local coordinate.
    """

    basis: sm.LegendreBasis | sm.PolynomialBasis


@dataclass(frozen=True, slots=True)
class StrainBasisTable:
    """Pack modes from all links referenced by a traversal.

    Args:
        components: Strain axis by generalized velocity column.
        coefficients: Rows combining elementary modes in ascending Legendre
            order. Direct recurrences and sampled modes need no rows.
        samples: Unscaled values by world, interval column and sample site.
            A single world row is shared when material coordinates agree.
    """

    components: np.ndarray
    coefficients: np.ndarray
    samples: np.ndarray


def prepare_strain_basis(choice: sm.GVS) -> StrainBasisLayout | None:
    """Select native recurrence or sampling for one link.

    Args:
        choice: Link discretization including its cell partition.

    Returns:
        Local column layout, or None for a rigid backbone.
    """
    basis = choice.basis
    if basis is None:
        return None
    # A subclass may implement a different sampling rule.
    components, modes = zip(*basis.columns, strict=True)
    if type(basis) in (sm.LegendreBasis, sm.PolynomialBasis):
        return PolynomialBasisLayout(basis, choice.cells, components, modes)
    return StrainBasisLayout(basis, choice.cells, components, modes)


def pack_coefficients(
    layouts: Iterable[StrainBasisLayout],
) -> tuple[np.ndarray, dict[sm.StrainBasis, int]]:
    """Pack each distinct transformation once in local column order.

    Args:
        layouts: Link layouts in traversal order.

    Returns:
        Padded coefficient rows and their starting offsets. Equal component
        widths with ordinary Legendre modes use an implicit identity.
    """
    rows = []
    offsets = {}
    for layout in layouts:
        if not isinstance(layout, PolynomialBasisLayout):
            continue
        basis = layout.basis
        if basis in offsets:
            continue
        if isinstance(basis, sm.LegendreBasis):
            if min(basis.mode_counts) == basis.num_modes:
                continue
            matrix = np.eye(basis.num_modes)
        else:
            matrix = np.asarray(basis.coefficients)
        offsets[basis] = len(rows)
        rows.extend(matrix[j] for j in layout.mode_indices)
    width = max((len(row) for row in rows), default=0)
    coefficients = np.zeros((len(rows), width))
    for index, row in enumerate(rows):
        coefficients[index, : len(row)] = row
    return coefficients, offsets


def sample_strain_basis(
    layout: StrainBasisLayout, fractions: np.ndarray, cells: np.ndarray
) -> np.ndarray:
    """Evaluate unscaled local columns at specified material sites.

    Args:
        layout: Link basis and column order.
        fractions: Material positions in units of reference link length.
        cells: Owning cells broadcastable to the sample grid. Integration
            intervals keep their own cell at the right endpoint.

    Returns:
        Scalar values with the sample grid followed by a local column axis.
    """
    local = 2 * (fractions * layout.cells - cells) - 1
    return layout.basis.tabulate(local)[..., layout.mode_indices]


def cell_strain_map(
    choice: sm.GVS, fractions: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Map material sites to compact strain matrices for frames and tendons.

    Args:
        choice: Spatial discretization of the selected link.
        fractions: Grid of material positions in the closed unit interval.

    Returns:
        First coordinate per site and unscaled weights with trailing axes
        (local coordinates, 6). Interior boundaries select the next cell.
    """
    layout = prepare_strain_basis(choice)
    if layout is None:
        return np.zeros(fractions.shape, np.int32), np.empty((*fractions.shape, 0, 6))
    cells = np.minimum((fractions * layout.cells).astype(np.int32), layout.cells - 1)
    width = len(layout.components)
    modes = np.zeros((*fractions.shape, width, 6))
    modes[..., np.arange(width), layout.components] = sample_strain_basis(
        layout, fractions, cells
    )
    return cells * width, modes
