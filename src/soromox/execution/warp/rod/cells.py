"""Host preparation of joint and cell traversals shared by dynamics and JVPs."""

import numpy as np
import warp as wp

from ..common.buffers import array


def coordinate_maps(operands, *, planar):
    """Check the internal column maps before either geometry applies base offsets.

    Args:
        operands: Planar or spatial segment data.
        planar: Whether the floating base contributes three velocities.

    Returns:
        Padded joint and link indices with one writer per internal coordinate.
    """
    segments, width = operands.num_segments, operands.max_dof
    internal = operands.num_internal_dofs
    if min(segments, operands.num_cells) < 1 or min(width, internal) < 0:
        raise ValueError("Invalid segment, cell or coordinate count")
    base = (3 if planar else 6) if operands.floating else 0
    if operands.num_velocities != internal + base:
        raise ValueError(
            "Velocity count does not match the base and internal coordinates"
        )
    joints = np.asarray(operands.joint_local_to_global)
    links = np.asarray(operands.link_local_to_global)
    for mapping in (joints, links):
        if mapping.shape != (segments, width) or mapping.dtype.kind not in "iu":
            raise ValueError(
                "Expected integer joint and link maps of shape (segments, max_dof)"
            )
    indices = np.stack((joints, links), axis=1)
    if (indices < -1).any() or not np.array_equal(
        np.sort(indices[indices >= 0]), np.arange(internal)
    ):
        raise ValueError(
            "Joint and link maps must cover each internal coordinate exactly once"
        )
    return joints, links


def active_nodes(operands, mass_points):
    """Map each active joint or cell to its workspace and inertia rows.

    Args:
        operands: Planar or spatial cell data with internal joint indices.
        mass_points: Number of cell exits carrying inertia per segment.

    Returns:
        Ordered pairs of node and inertia indices. A negative inertia index
        denotes pure transport. Skip identity joints and the massless tail.
    """
    segments, cells = operands.num_segments, operands.num_cells
    if not 0 <= mass_points <= cells:
        raise ValueError("Inertia rows must correspond to cell exits")
    joints = (np.asarray(operands.joint_local_to_global) >= 0).any(axis=1) | (
        np.asarray(operands.joint_reference).reshape(segments, -1) != 0
    ).any(axis=1)
    nodes = []
    for segment, active in enumerate(joints):
        joint = segment * (cells + 1)
        if active:
            nodes.append((joint, -1))
        for cell in range(mass_points if segment == segments - 1 else cells):
            item = segment * mass_points + cell if cell < mass_points else -1
            nodes.append((joint + cell + 1, item))
    return nodes


@wp.struct
class PlanarCellGrid:
    """Immutable node samples, masses and column ranges for one planar rod."""

    floating: bool
    columns: wp.array2d[wp.int32]
    ranges: wp.array[wp.vec3i]
    lengths: wp.array[wp.float64]
    reference: wp.array2d[wp.vec3d]
    basis: wp.array3d[wp.vec3d]
    weighted_inertias: wp.array2d[wp.float64]
    gravity: wp.array[wp.vec3d]


def planar_cell_grid(op, device):
    """Pack the shared joint and link layout into planar node arrays.

    Args:
        op: Planar cell operands in segment order.
        device: Target Warp device.

    Returns:
        Device constants shared by independent prepared operations.
    """
    data = PlanarCellGrid()
    data.floating = op.floating
    segments, cells, width = op.num_segments, op.num_cells, op.max_dof
    internal = op.num_internal_dofs
    joints, links = coordinate_maps(op, planar=True)

    def field(name, shape, *, index=False):
        """Check the shape before broadcasting into a padded node array."""
        values = np.asarray(getattr(op, name))
        if values.shape != shape or (index and values.dtype.kind not in "iu"):
            raise ValueError(f"Expected {name} with shape {shape}")
        return values

    lengths = field("segment_lengths", (segments,))
    widths = field("cell_widths", (segments, cells))
    if not (np.isfinite(lengths) & (lengths > 0)).all():
        raise ValueError("Segment lengths must be finite and positive")
    if np.any(widths < 0) or not np.allclose(widths.sum(axis=1), 1.0):
        raise ValueError(
            "Normalized cell_widths must be nonnegative and sum to one per segment"
        )
    masses = np.asarray(op.weighted_inertias, dtype=np.float64)
    if (
        masses.ndim != 3
        or masses.shape[0] != segments
        or not 1 <= masses.shape[1] <= cells
        or masses.shape[2] not in (3, 9)
    ):
        raise ValueError(
            "Expected weighted_inertias with shape (segments, points, 3 or 9)"
        )
    points = masses.shape[1]

    # The joint exponential is exactly the constant sample rule with unit
    # scale. Its twist is already integrated and carries no inertia.
    stride = cells + 1
    distances = np.ones((segments, stride))
    distances[:, 1:] = lengths[:, None] * widths
    reference = np.empty((segments, stride, 2, 3))
    reference[:, 0] = field("joint_reference", (segments, 3))[:, None]
    reference[:, 1:, 0] = field("link_reference_z1", (segments, cells, 3))
    reference[:, 1:, 1] = field("link_reference_z2", (segments, cells, 3))
    basis = np.empty((segments, stride, 2, width, 3))
    basis[:, 0] = field("joint_basis", (segments, 3, width)).transpose(0, 2, 1)[:, None]
    components = None
    if op.link_basis_rows is not None:
        rows = field("link_basis_rows", (segments, width), index=True)
        if ((rows < 0) | (rows >= 3))[links >= 0].any():
            raise ValueError(
                "Active link_basis_rows must index a planar strain component"
            )
        components = rows[:, None, :, None] == np.arange(3)
    for sample, name in enumerate(("link_basis_z1_values", "link_basis_z2_values")):
        if components is None:
            basis[:, 1:, sample] = field(name, (segments, cells, width, 3))
        else:
            values = field(name, (segments, cells, width))
            basis[:, 1:, sample] = values[..., None] * components
    constant = field("link_constant_strain", (segments,)).astype(bool)
    reference[constant, 1:, 1] = reference[constant, 1:, 0]
    basis[constant, 1:, 1] = basis[constant, 1:, 0]

    columns = np.empty((segments, stride, width), dtype=np.int32)
    columns[:, 0] = joints
    columns[:, 1:] = links[:, None]
    # Bind padded columns to a valid index with a zero basis. This keeps
    # the inner sampling loop independent of padding and base type.
    padding = columns < 0
    basis.transpose(0, 1, 3, 2, 4)[padding] = 0.0
    columns += 3 if op.floating else 0
    columns[padding] = 0

    # Pack the active chain once so the device walks consecutive nodes.
    # A zero inertia transports motion through a joint or a massless cell.
    active, items = np.asarray(active_nodes(op, points)).T
    inertias = np.zeros((len(active), masses.shape[-1]))
    inertias[items >= 0] = masses.reshape(-1, masses.shape[-1])[items[items >= 0]]
    # A coordinate reduces just its own joint or link. The final link may
    # omit terminal cells beyond the last inertia in the active sweep.
    ranges = np.empty((internal, 3), dtype=np.int32)
    indices = np.stack((joints, links), axis=1)
    segment, link, local = np.nonzero(indices >= 0)
    counts = np.where(segment == segments - 1, points, cells)
    starts = np.searchsorted(active, segment * stride + link)
    ranges[indices[segment, link, local]] = np.column_stack(
        (starts, np.where(link, counts, 1), local)
    )
    nodes = segments * stride
    data.ranges = wp.array(ranges, dtype=wp.vec3i, device=device)
    data.columns = array(columns.reshape(nodes, width)[active], device)
    data.lengths = array(distances.ravel()[active], device)
    data.reference = wp.array(
        reference.reshape(nodes, 2, 3)[active], dtype=wp.vec3d, device=device
    )
    data.basis = wp.array(
        basis.reshape(nodes, 2, width, 3)[active], dtype=wp.vec3d, device=device
    )
    data.gravity = wp.array(field("gravity", (3,))[None], dtype=wp.vec3d, device=device)
    data.weighted_inertias = array(inertias, device)
    return data


def make_planar_samples(data_type, *, with_acceleration):
    """Specialize the same two-node sampling loop for assembly and residuals."""

    @wp.func
    def planar_samples(
        data: data_type,
        q: wp.array2d[wp.float64],
        v: wp.array2d[wp.float64],
        a: wp.array2d[wp.float64],
        row: int,
        node: int,
    ):
        """Apply each basis column once to all three inputs at both Gauss nodes.

        Args:
            data: Ordered nodes with a fixed strain basis.
            q: Configurations or their directions.
            v: Velocities or their directions.
            a: Accelerations or their directions, unused for forward assembly.
            row: State or direction row.
            node: Joint or cell index.

        Returns:
            Both samples of strain, rate and acceleration excluding the reference.
        """
        q1, q2 = wp.vec3d(), wp.vec3d()
        v1, v2 = wp.vec3d(), wp.vec3d()
        a1, a2 = wp.vec3d(), wp.vec3d()
        for i in range(data.basis.shape[2]):
            index = data.columns[node, i]
            first = data.basis[node, 0, i]
            second = data.basis[node, 1, i]
            q1 += first * q[row, index]
            q2 += second * q[row, index]
            v1 += first * v[row, index]
            v2 += second * v[row, index]
            if wp.static(with_acceleration):
                a1 += first * a[row, index]
                a2 += second * a[row, index]
        return q1, q2, v1, v2, a1, a2

    return planar_samples
