"""Represent constant strain as an order zero basis for native Warp recording.

The recorded GVS sweep visits all quadrature points and the tip in order.
For constant strain its Magnus commutator vanishes, so the product of cell
exponentials equals the PCS exponential at each point. Use the original
weighted inertias, active coordinates and reference strains throughout.
"""

import numpy as np
import warp as wp

from ..common.buffers import array
from ..gvs.operands import GVSFloatingOperands, GVSOperands
from ..gvs.recorded.kinematics import _RecordedKinematics
from ..gvs.strain_parameterization import BASIS_FAMILY_LEGENDRE


def _spatial(values):
    """Embed planar angular and linear rows in the spatial (wz, vx, vy) slots."""
    return np.pad(values, [(0, 0)] * (values.ndim - 1) + [(2, 1)])


def _cell_endpoints(model):
    """Normalize quadrature and tip distances in each segment."""
    return np.asarray(model.dynamics_local_points) / np.asarray(model.L)[:, None]


def dynamics_operands(model):
    """Build the shared spatial recording operands from the PCS quadrature grid."""
    count, dofs = model.num_segments, model.num_internal_dofs
    lengths = np.asarray(model.L)
    points = _cell_endpoints(model)
    cells = points.shape[1]
    indices = np.asarray(model.active_strain_indices)
    scales = np.asarray(model.active_strain_scales)
    reference = np.asarray(model.xi_ref).reshape(count, -1)
    masses = np.asarray(model.weighted_inertias)
    gravity = np.asarray(model.g if model.floating_base else model.gravity_base)
    if model.is_planar:
        reference, gravity = _spatial(reference), _spatial(gravity)
        if masses.shape[-1] == 3:
            masses = _spatial(masses)
        else:
            full = masses.reshape(count, -1, 3, 3)
            masses = np.pad(full, ((0, 0), (0, 0), (2, 1), (2, 1))).reshape(
                count, -1, 36
            )

    # Pack active rows in spatial order, including segments without coordinates.
    active = indices >= 0
    width = max(1, int(active.sum(axis=1).max()))
    mapping = np.full((count, width), -1, dtype=np.int32)
    inverse = np.full((count, dofs), -1, dtype=np.int32)
    rows = np.full_like(mapping, -1)
    basis = np.zeros((count, width))
    segment, component = np.nonzero(active)
    local = (np.cumsum(active, axis=1) - 1)[active]
    mapping[segment, local] = indices[active]
    inverse[segment, indices[active]] = local
    rows[segment, local] = component + (2 if model.is_planar else 0)
    basis[segment, local] = scales[active]
    values = np.repeat(basis[:, None, :], cells, axis=1)
    strains = np.repeat(reference[:, None, :], cells, axis=1)
    common = {
        "num_segments": count,
        "max_dof": width,
        "num_cells": cells,
        "block_dim": 1,
        "joint_basis": np.zeros((count, 6, width)),
        "joint_reference": np.zeros((count, 6)),
        "joint_local_to_global": np.full_like(mapping, -1),
        "joint_global_to_local": np.full_like(inverse, -1),
        "link_local_to_global": mapping,
        "link_global_to_local": inverse,
        "active_dofs_per_segment": model.active_dof_ends,
        "link_basis_z1_values": values,
        "link_basis_z2_values": values,
        "link_basis_rows": rows,
        "link_reference_z1": strains,
        "link_reference_z2": strains,
        "segment_lengths": lengths,
        "cell_widths": np.diff(points, axis=1, prepend=0.0),
        "weighted_inertias": masses,
    }
    if model.floating_base:
        return GVSFloatingOperands(
            **common,
            num_internal_dofs=dofs,
            num_velocities=dofs + 6,
            gravity_world=gravity,
        )
    return GVSOperands(**common, num_dofs=dofs, gravity_base=gravity)


class RecordedPCSKinematics(_RecordedKinematics):
    """Sample the same constant basis between retained quadrature nodes."""

    def __init__(self, model, samples, dynamics):
        base = np.eye(4)
        if not model.floating_base:
            if model.is_planar:
                angle, x, y = np.asarray(model.fixed_base_pose)
                c, s = np.cos(angle), np.sin(angle)
                base[:2, :2] = [[c, -s], [s, c]]
                base[:2, 3] = (x, y)
            else:
                base = np.asarray(model.g0)
        active = np.asarray(model.active_strain_indices) >= 0
        if model.is_planar:
            active = _spatial(active)
        grid = _cell_endpoints(model)
        super().__init__(
            samples,
            dynamics,
            base_transform=base,
            integration_points=np.pad(grid, ((0, 0), (1, 0))),
            basis_type_index=np.full(model.num_segments, BASIS_FAMILY_LEGENDRE),
            basis_active_params=active,
            basis_order_params=np.zeros_like(active),
            # Both Magnus samples see exactly the same constant strain.
            magnus_points=(0.5, 0.5),
            scale_rotational_basis_by_length=model.scale_rotational_basis_by_length,
            global_eps=model.global_eps,
            tangent_eps=model.tangent_eps,
        )


@wp.func
def _spatial_column(i: int):
    """Map (wz, vx, vy, internal...) into the floating spatial velocity."""
    return i + 2 if i < 3 else i + 3


@wp.kernel
def _lift_base(
    q: wp.array2d[wp.float64],
    v: wp.array2d[wp.float64],
    configuration: wp.array2d[wp.float64],
    velocity: wp.array2d[wp.float64],
):
    """Embed planar base motion with a scalar-last quaternion."""
    e = wp.tid()
    half = q[e, 0] * wp.float64(0.5)
    configuration[e, 2] = wp.sin(half)
    configuration[e, 3] = wp.cos(half)
    configuration[e, 4] = q[e, 1]
    configuration[e, 5] = q[e, 2]
    for i in range(3, q.shape[1]):
        configuration[e, i + 4] = q[e, i]
    for i in range(v.shape[1]):
        velocity[e, _spatial_column(i)] = v[e, i]


@wp.kernel
def _project_terms(
    mass: wp.array3d[wp.float64],
    bias: wp.array2d[wp.float64],
    gravity: wp.array2d[wp.float64],
    out_mass: wp.array3d[wp.float64],
    out_bias: wp.array2d[wp.float64],
    out_gravity: wp.array2d[wp.float64],
):
    """Restrict the spatial inertia and generalized forces to planar velocities."""
    e, i = wp.tid()
    row = _spatial_column(i)
    out_bias[e, i] = bias[e, row]
    out_gravity[e, i] = gravity[e, row]
    for j in range(out_bias.shape[1]):
        out_mass[e, i, j] = mass[e, row, _spatial_column(j)]


def lift_base(q, v):
    """Allocate and record the spatial state of a planar floating batch."""
    n, d = q.shape
    config = wp.zeros((n, d + 4), dtype=wp.float64, device=q.device, requires_grad=True)
    velocity = wp.zeros(
        (n, d + 3), dtype=wp.float64, device=q.device, requires_grad=True
    )
    wp.launch(_lift_base, n, inputs=[q, v], outputs=[config, velocity], device=q.device)
    return config, velocity


def project_terms(mass, bias, gravity):
    """Return the planar floating dynamics terms on the same tape."""
    n, d = bias.shape
    d -= 3
    outputs = tuple(
        wp.empty(shape, dtype=wp.float64, device=bias.device, requires_grad=True)
        for shape in ((n, d, d), (n, d), (n, d))
    )
    wp.launch(
        _project_terms,
        (n, d),
        inputs=[mass, bias, gravity],
        outputs=list(outputs),
        device=bias.device,
    )
    return outputs


@wp.kernel
def _project_samples(
    q: wp.array2d[wp.float64],
    angle_map: wp.array2d[wp.float64],
    eps: wp.float64,
    transforms: wp.array4d[wp.float64],
    spatial: wp.array4d[wp.float64],
    poses: wp.array3d[wp.float64],
    jac: wp.array4d[wp.float64],
):
    """Match PlanarPCS pose conventions and select the in-plane Jacobian rows."""
    e, s = wp.tid()
    floating = spatial.shape[3] != jac.shape[3]
    angle = wp.float64(0.0)
    if floating:
        # The JAX floating base composition extracts the principal angle.
        theta = wp.atan2(transforms[e, s, 1, 0], transforms[e, s, 0, 0])
        if wp.abs(theta) >= eps:
            angle = theta
    else:
        # A fixed base accumulates curvature, including complete revolutions.
        angle = angle_map[s, q.shape[1]]
        for i in range(q.shape[1]):
            angle += angle_map[s, i] * q[e, i]
    poses[e, s, 0] = angle
    poses[e, s, 1] = transforms[e, s, 0, 3]
    poses[e, s, 2] = transforms[e, s, 1, 3]
    for i in range(jac.shape[3]):
        source = _spatial_column(i) if floating else i
        for k in range(3):
            jac[e, s, k, i] = spatial[e, s, k + 2, source]


def angle_map(model, samples, device):
    """Integrate reference and active curvature up to each sample, including base yaw."""
    if model.floating_base:
        return None
    lengths = np.asarray(model.L)
    starts = np.asarray(model.L_cum)[:-1]
    distances = np.clip(samples[:, None] - starts, 0.0, lengths)
    angles = np.zeros((len(samples), model.num_coordinates + 1))
    angles[:, -1] = distances @ np.asarray(model.xi_ref).reshape(-1, 3)[:, 0]
    angles[:, -1] += float(model.fixed_base_pose[0])
    indices = np.asarray(model.active_strain_indices)[:, 0]
    active = indices >= 0
    angles[:, indices[active]] = (
        distances[:, active] * np.asarray(model.active_strain_scales)[active, 0]
    )
    return array(angles, device)


def project_samples(q, angles, eps, transforms, spatial):
    """Return planar poses and inertial Jacobians on the same tape."""
    n, s = transforms.shape[:2]
    poses = wp.empty((n, s, 3), dtype=wp.float64, device=q.device, requires_grad=True)
    jac = wp.empty(
        (n, s, 3, q.shape[1]), dtype=wp.float64, device=q.device, requires_grad=True
    )
    wp.launch(
        _project_samples,
        (n, s),
        inputs=[q, angles, wp.float64(eps), transforms, spatial],
        outputs=[poses, jac],
        device=q.device,
    )
    return poses, jac
