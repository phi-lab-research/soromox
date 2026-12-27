"""Planar integration nodes and local motion for forward dynamics and JVPs."""

import numpy as np
import warp as wp

from ...common.buffers import array
from ...common.lie_algebra.jacobian_coefficients import (
    planar_left_jacobian_coefficients,
    planar_left_jacobian_derivatives,
)
from ...common.magnus import magnus_acceleration, magnus_kinematics
from ...common.se2 import (
    _inverse_adjoint,
    _left_jacobian_directional_derivative,
    _small_adjoint,
)
from .topology import active_nodes, coordinate_maps

wp.set_module_options({"enable_backward": False})


@wp.struct
class PlanarCellData:
    """Packed joints and cells shared by planar dynamics and its derivatives.

    Attributes:
        floating: Whether the first three coordinates describe base motion.
        columns: State column for each local basis vector at each node.
        ranges: First node, node count and local column per internal coordinate.
        lengths: Physical cell lengths or unit scale for integrated joint twists.
        reference: Reference strains at the two Gauss samples of each node.
        basis: Planar basis vectors by node, sample and local column.
        weighted_inertias: Diagonal or flattened full inertia at each exit.
        gravity: Gravity in world axes for a floating base or mount axes otherwise.
    """

    floating: bool
    columns: wp.array2d[wp.int32]
    ranges: wp.array[wp.vec3i]
    lengths: wp.array[wp.float64]
    reference: wp.array2d[wp.vec3d]
    basis: wp.array3d[wp.vec3d]
    weighted_inertias: wp.array2d[wp.float64]
    gravity: wp.array[wp.vec3d]


def planar_cell_data(op, device):
    """Pack the shared joint and link layout into planar node arrays.

    Args:
        op: Planar cell operands in segment order.
        device: Target Warp device.

    Returns:
        Device constants shared by independent prepared operations.
    """
    data = PlanarCellData()
    data.floating = op.floating
    segments, cells, width = op.num_segments, op.num_cells, op.max_dof
    internal = op.num_internal_dofs
    joints, links = coordinate_maps(op, planar=True)

    def field(name, shape, *, index=False):
        """Validate a field before packing the node arrays.

        Args:
            name: Attribute to read from the cell operands.
            shape: Required dimensions before padding.
            index: Require integer values for a column or component map.

        Returns:
            The validated field as a NumPy array.
        """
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
    """Build the strain sampler for forward assembly or inertial force JVPs.

    Args:
        data_type: Warp struct type providing basis vectors and state columns.
        with_acceleration: Include acceleration samples in the generated function.

    Returns:
        A Warp function that evaluates strain, strain rate and strain acceleration
        at both Gauss nodes. Forward assembly receives zero acceleration samples.
    """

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


@wp.func
def local_motion(omega: wp.vec3d, omega_dot: wp.vec3d, omega_ddot: wp.vec3d):
    """Evaluate the exponential and local motion for an integrated planar twist.

    Args:
        omega: Integrated twist in angular, x and y order.
        omega_dot: First time derivative of the integrated twist.
        omega_ddot: Second time derivative including Magnus curvature.

    Returns:
        Inverse adjoint, left Jacobian and local velocity and acceleration in
        the entrance frame.
    """
    z = omega[0]
    values = planar_left_jacobian_coefficients(z, wp.float64(0.0))
    slopes = planar_left_jacobian_derivatives(z, values)
    A = _small_adjoint(omega)
    A2 = A * A
    T = wp.identity(n=3, dtype=wp.float64) + values[1] * A + values[2] * A2
    Td = _left_jacobian_directional_derivative(
        A,
        A2,
        _small_adjoint(omega_dot),
        wp.float64(2.0) * z * omega_dot[0],
        values,
        slopes,
    )
    inverse = _inverse_adjoint(omega, wp.float64(1.0), values)
    return inverse, T, T * omega_dot, T * omega_ddot + Td * omega_dot


@wp.func
def cell_kinematics_from_samples(
    xi1: wp.vec3d,
    xi2: wp.vec3d,
    v1: wp.vec3d,
    v2: wp.vec3d,
    a1: wp.vec3d,
    a2: wp.vec3d,
    distance: wp.float64,
):
    """Integrate a joint or link cell and evaluate motion in its entrance frame.

    For a joint or a constant strain cell, the two samples coincide.
    The quadratic strain rate term contributes even at zero generalized
    acceleration when the two rate samples differ.

    Args:
        xi1: Planar strain at the first Gauss node, including reference strain.
        xi2: Planar strain at the second Gauss node, including reference strain.
        v1: Strain rate at the first node.
        v2: Strain rate at the second node.
        a1: Strain acceleration at the first node.
        a2: Strain acceleration at the second node.
        distance: Cell length, or one for an integrated joint twist.

    Returns:
        Inverse adjoint, left Jacobian, local velocity and local acceleration,
        then the Magnus twist, its first and second time derivatives, and
        the two weights for the sample sum and Lie bracket.
    """
    omega, rate, alpha, weight = magnus_kinematics(xi1, xi2, v1, v2, distance, 0)
    acc = magnus_acceleration(xi1, xi2, v1, v2, a1, a2, alpha, weight)
    transform, tangent, velocity, bias = local_motion(omega, rate, acc)
    return transform, tangent, velocity, bias, omega, rate, acc, alpha, weight
