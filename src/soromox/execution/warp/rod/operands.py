"""Rod data for direct point evaluation and ordered cell integration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Self

import equinox as eqx
import numpy as np
from jax import Array
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    import warp as wp


@dataclass(frozen=True, slots=True)
class PlanarPointOperands:
    """SE(2) quadrature points and tips for segments with constant strain.

    Each segment has one strain sample in angular, x, y order. Point distances
    are measured in metres from the segment entrance and include the tip.
    Indices cover each internal velocity column exactly once, starting at 3
    for a floating base and 0 otherwise. Inactive components use -1.
    Gravity uses world axes for floating rods and mount axes for fixed rods.
    """

    num_velocities: int
    floating: bool
    indices: wp.array2d[wp.int32]
    scales: wp.array2d[wp.float64]
    reference: wp.array[wp.vec3d]
    points: wp.array2d[wp.float64]
    masses: wp.array2d[wp.mat33d]
    gravity: wp.array[wp.vec3d]
    eps: wp.array[wp.float64]


@dataclass(frozen=True, slots=True)
class SpatialPointOperands:
    """SE(3) quadrature points and tips for segments with constant strain.

    Point distances are measured in metres from the segment entrance and
    include the tip, which may carry an inertia. Mass rows hold six
    diagonal or 36 dense entries.
    Indices cover each internal velocity column exactly once, starting at 0
    for either base. Inactive components use -1. Floating configurations have
    seven base entries and velocities have six. Gravity uses world axes for
    floating rods and mount axes for fixed rods.
    """

    num_velocities: int
    floating: bool
    indices: wp.array2d[wp.int32]
    scales: wp.array2d[wp.float64]
    reference: wp.array2d[wp.float64]
    points: wp.array2d[wp.float64]
    masses: wp.array2d[wp.float64]
    gravity: wp.array[wp.float64]


class _CellOperands(eqx.Module):
    """Ordered integration cells and joints for rod dynamics.

    Each segment starts with a joint followed by ``num_cells`` cells. Multiply
    the normalized cell widths by the segment length to get distances in
    metres. Each cell has two Gauss nodes at fractions ``0.5 ± sqrt(3)/6``
    of its length. For constant strain, repeat the reference and basis at
    both nodes and set ``link_constant_strain`` for that segment.

    Joint and link maps index internal coordinates. Use -1 for unused
    slots. Each coordinate belongs to one joint or link and can affect
    all cells in that link. Gravity uses world axes for floating rods
    and mount axes for fixed rods.
    """

    _dimension: ClassVar[int]
    floating: bool = eqx.field(static=True)
    num_segments: int = eqx.field(static=True)
    num_cells: int = eqx.field(static=True)
    num_internal_dofs: int = eqx.field(static=True)
    num_velocities: int = eqx.field(static=True)
    max_dof: int = eqx.field(static=True)
    block_dim: int = eqx.field(static=True)

    segment_lengths: Array
    cell_widths: Array

    joint_local_to_global: Array
    joint_global_to_local: Array
    link_local_to_global: Array
    link_global_to_local: Array
    active_dofs_per_segment: Array

    joint_basis: Array
    joint_reference: Array
    link_basis_rows: Array | None
    link_basis_z1_values: Array
    link_basis_z2_values: Array
    link_constant_strain: Array
    link_reference_z1: Array
    link_reference_z2: Array

    weighted_inertias: Array
    gravity: Array

    @classmethod
    def from_samples(
        cls,
        lengths: ArrayLike,
        reference: ArrayLike,
        basis: ArrayLike,
        weighted_inertias: ArrayLike,
        gravity: ArrayLike,
        *,
        floating: bool = False,
    ) -> Self:
        """Build a single link with dense affine samples and an identity joint.

        The strain dimension K is three for SE(2) and six for SE(3).
        Use angular components first in both geometries.

        Args:
            lengths: Physical lengths in metres of the C cells from base to tip.
            reference: Reference strains at both Gauss nodes, shape (C, 2, K).
            basis: Columns for N internal coordinates, shape (C, 2, N, K).
            weighted_inertias: Inertia at each cell exit, shape (C, K) or (C, K*K).
                Use a zero row for an interval that only transports motion.
            gravity: Gravity in world axes for a floating base or mount axes otherwise.
            floating: Whether the base moves.

        Returns:
            Model arrays ready for preparation on a Warp device.
        """
        k = cls._dimension
        lengths = np.asarray(lengths, dtype=np.float64)
        reference = np.asarray(reference, dtype=np.float64)
        basis = np.asarray(basis, dtype=np.float64)
        weighted_inertias = np.asarray(weighted_inertias, dtype=np.float64)
        gravity = np.asarray(gravity, dtype=np.float64)
        cells = lengths.size
        if (
            lengths.shape != (cells,)
            or not cells
            or not (np.isfinite(lengths) & (lengths > 0)).all()
        ):
            raise ValueError("Cell lengths must be finite and positive")
        if reference.shape != (cells, 2, k):
            raise ValueError(f"Expected reference with shape (cells, 2, {k})")
        if basis.ndim != 4 or basis.shape[:2] != (cells, 2) or basis.shape[3] != k:
            raise ValueError(
                f"Expected basis with shape (cells, 2, internal DOFs, {k})"
            )
        if weighted_inertias.shape not in ((cells, k), (cells, k * k)):
            raise ValueError(
                f"Expected {k} or {k * k} weighted_inertias entries per cell"
            )
        if gravity.shape != (k,):
            raise ValueError(f"Expected gravity with shape ({k},)")
        n = basis.shape[2]
        columns = np.arange(n, dtype=np.int32)[None, :]
        length = lengths.sum()
        return cls(
            floating=floating,
            num_segments=1,
            num_cells=cells,
            num_internal_dofs=n,
            num_velocities=n + (k if floating else 0),
            max_dof=n,
            block_dim=1,
            segment_lengths=np.array([length]),
            cell_widths=lengths[None, :] / length,
            joint_local_to_global=np.full_like(columns, -1),
            joint_global_to_local=np.full_like(columns, -1),
            link_local_to_global=columns,
            link_global_to_local=columns,
            active_dofs_per_segment=np.array([n], dtype=np.int32),
            joint_basis=np.zeros((1, k, n)),
            joint_reference=np.zeros((1, k)),
            link_basis_rows=None,
            link_basis_z1_values=basis[None, :, 0],
            link_basis_z2_values=basis[None, :, 1],
            link_constant_strain=np.zeros(1, dtype=np.int32),
            link_reference_z1=reference[None, :, 0],
            link_reference_z2=reference[None, :, 1],
            weighted_inertias=weighted_inertias[None, ...],
            gravity=gravity,
        )


class PlanarCellOperands(_CellOperands):
    """Ordered SE(2) cells and joints in angular, x, y order.

    Each segment starts with a joint. The two Gauss nodes of every cell
    store reference strains and basis values. Use identical samples for
    constant strain. A floating base adds three entries to both configuration
    and velocity before the internal coordinates.

    Each link column selects a strain component with ``link_basis_rows``.
    For columns that affect several components, set ``link_basis_rows`` to
    None and supply three values per column at each Gauss node.
    Weighted inertias have three diagonal or nine row-major entries.
    Gravity uses world axes for floating rods and mount axes for fixed rods.
    """

    _dimension = 3


class SpatialCellOperands(_CellOperands):
    """Ordered SE(3) cells and joints with angular components first.

    Each segment starts with a joint. The two Gauss nodes of every cell
    store reference strains and basis values. Use identical samples for
    constant strain. A floating base adds seven configuration entries
    and six velocities before the internal coordinates.

    Each link column selects a strain component with ``link_basis_rows``
    and stores one value per Gauss node. For columns that affect several
    components, set ``link_basis_rows`` to None and supply six values per
    column at each Gauss node. Weighted inertias have six
    diagonal or 36 row-major entries. Gravity uses world axes for floating
    rods and mount axes for fixed rods.
    """

    _dimension = 6


@dataclass(frozen=True, slots=True)
class RodKinematicsOperands:
    """Model constants for sampling a recorded spatial rod.

    Attributes:
        base_transform: Initial homogeneous transform in the sampling frame.
        integration_points: Normalized cell boundaries per segment, including zero.
        basis_type_index: Basis family identifier for each segment.
        basis_active_params: Active basis rows for each segment.
        basis_order_params: Polynomial or harmonic order for each strain row.
        magnus_points: Two normalized quadrature locations within a cell.
        scale_rotational_basis_by_length: Whether to divide angular basis values by segment length.
        global_eps: Threshold for the exponential map near zero rotation.
        tangent_eps: Threshold for the tangent operator near zero rotation.
    """

    base_transform: ArrayLike
    integration_points: ArrayLike
    basis_type_index: ArrayLike
    basis_active_params: ArrayLike
    basis_order_params: ArrayLike
    magnus_points: ArrayLike
    scale_rotational_basis_by_length: bool
    global_eps: float
    tangent_eps: float
