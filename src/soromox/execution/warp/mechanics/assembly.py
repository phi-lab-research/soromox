# ruff: noqa: UP018
"""Joint, material and attached inertia projection for serial models."""

import warp as wp

from ...mechanics import layout
from ...mechanics import serial as s
from ..math.lie_algebra import so3
from ..math.spatial import Vec6d, angular_part, linear_part
from .kinematics import Path, point_column
from .strain import basis_column


@wp.struct
class Dynamics:
    sites: wp.array2d[wp.float64]
    joints: wp.array2d[int]
    impedance: wp.array2d[wp.float64]
    terms: wp.array2d[wp.float64]


@wp.struct
class Mass:
    mass: wp.float64
    com: wp.vec3d
    inertia_com: wp.mat33d


@wp.func
def joint_terms(
    data: Dynamics,
    params: wp.array2d[wp.float64],
    world: int,
    offset: int,
    num_dofs: int,
) -> bool:
    """Initialize inertia and passive compensation in velocity order.

    Args:
        data: Model offsets, coupling coefficients and scratch.
        params: Packed physical inputs and state.
        world: Group row.
        offset: Index of the first configuration coordinate.
        num_dofs: Velocity width.

    Returns:
        Whether the scalar joint axes are unit vectors.
    """
    valid = bool(True)
    passive = num_dofs * num_dofs + 2 * num_dofs
    for j in range(data.terms.shape[1]):
        data.terms[world, j] = wp.float64(0.0)
    for j in range(data.joints.shape[0]):
        index = data.joints[j, 0]
        axis = data.joints[j, 1]
        field = data.joints[j, 2]
        direction = wp.vec3d(
            params[world, axis], params[world, axis + 1], params[world, axis + 2]
        )
        if wp.abs(wp.length(direction) - wp.float64(1.0)) >= wp.float64(1e-5):
            valid = False
        data.terms[world, index * num_dofs + index] = params[
            world, field + layout.ARMATURE
        ]
        effort = (
            params[world, field + layout.STIFFNESS]
            * (params[world, offset + index] - params[world, field + layout.REST])
            + params[world, field + layout.DAMPING]
            * params[world, offset + num_dofs + index]
            - data.impedance[index, 0]
        )
        for k in range(2 * num_dofs):
            effort += data.impedance[index, 1 + k] * params[world, offset + k]
        data.terms[world, passive + index] = effort
    return valid


@wp.func
def section_terms(
    data: Dynamics,
    path: Path,
    params: wp.array2d[wp.float64],
    world: int,
    offset: int,
    num_dofs: int,
    site: int,
) -> Mass:
    """Evaluate central inertia and project the local elastic stress.

    Args:
        data: Mass site descriptors and term buffers.
        path: Motion nodes with local basis indices.
        params: Physical parameters and state.
        world: Group row.
        offset: First configuration column.
        num_dofs: Velocity width.
        site: Mass site in quadrature or attachment order.

    Returns:
        Central mass properties with negative mass marking invalid input.
    """
    out = Mass()
    field = int(data.sites[site, layout.FIELD])
    shape = int(data.sites[site, layout.SHAPE])
    if shape == layout.BODY:
        out.mass = params[world, field + layout.MASS]
        for a in range(3):
            out.com[a] = params[world, field + layout.COM + a]
            for b in range(3):
                out.inertia_com[a, b] = params[
                    world, field + layout.INERTIA_COM + a * 3 + b
                ]
        return out

    ds = (
        params[world, int(data.sites[site, layout.LENGTH])]
        * data.sites[site, layout.WEIGHT]
    )
    rho = params[world, field + layout.DENSITY]
    young = params[world, field + layout.YOUNG]
    nu = params[world, field + layout.POISSON]
    h = params[world, field + layout.HEIGHT]
    w = h
    if shape != layout.CIRCLE:
        w = params[world, field + layout.WIDTH]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    two = wp.float64(2.0)
    four = wp.float64(4.0)
    if (
        ds <= zero
        or h <= zero
        or w <= zero
        or rho < zero
        or young <= zero
        or nu <= -one
        or nu >= wp.float64(0.5)
    ):
        out.mass = -one
        return out
    area = h * w
    moment = area / wp.float64(12.0)
    torsion = wp.float64(0.0)
    if shape == layout.RECTANGLE:
        t = wp.min(h, w) * wp.float64(0.5)
        perimeter = two * (h + w - two * t)
        mid = (h - t) * (w - t)
        torsion = four * mid * mid * t / perimeter + perimeter * t * t * t / wp.float64(
            3.0
        )
    else:
        area = area * wp.float64(3.141592653589793)
        moment = area / four
        torsion = area * h * h * w * w / (h * h + w * w)
    iy = moment * w * w
    iz = moment * h * h
    rotation = so3.exp(wp.vec3d(params[world, field + layout.ANGLE], zero, zero))
    out.mass = rho * area * ds
    out.inertia_com = (
        rotation
        * wp.diag(wp.vec3d(iy + iz, iy, iz) * (rho * ds))
        * wp.transpose(rotation)
    )
    node = path.targets[site]
    first = int(path.steps[node, s.START])
    stop = int(path.steps[node, s.STOP])
    fraction = data.sites[site, layout.FRACTION]
    delta_xi = Vec6d()
    for j in range(first, stop):
        delta_xi += (
            basis_column(path.steps, path.components, node, j, fraction)
            * params[world, offset + j]
        )
    shear = young / (two * (one + nu))
    bending = (
        rotation
        * wp.diag(wp.vec3d(shear * torsion, young * iy, young * iz))
        * wp.transpose(rotation)
        * angular_part(delta_xi)
    )
    transverse = shear * wp.float64(5.0) / wp.float64(6.0)
    tension = (
        wp.diag(wp.vec3d(young, transverse, transverse)) * linear_part(delta_xi) * area
    )
    stress = Vec6d(
        bending[0], bending[1], bending[2], tension[0], tension[1], tension[2]
    )
    for j in range(first, stop):
        column = basis_column(path.steps, path.components, node, j, fraction)
        data.terms[world, num_dofs * num_dofs + 2 * num_dofs + j] += ds * wp.dot(
            column, stress
        )
    return out


@wp.func
def accumulate_point_inertia(
    data: Dynamics,
    path: Path,
    world: int,
    num_dofs: int,
    node: int,
    body: Mass,
    gravity: wp.vec3d,
    compute_inertia: bool,
    compute_coriolis: bool,
    compute_gravity: bool,
) -> None:
    """Project one center of mass into generalized coordinates.

    Args:
        data: Output term buffers.
        path: Poses, spatial velocities and Jacobian columns.
        world: Group row.
        num_dofs: Velocity width.
        node: Motion index.
        body: Local mass properties.
        gravity: World gravitational acceleration.
        compute_inertia: Accumulate the symmetric matrix.
        compute_coriolis: Project the convective acceleration.
        compute_gravity: Project the gravity compensation.

    Returns:
        None. Add the requested contributions in place.
    """
    motion = path.poses[world, node]
    position = motion.position + motion.rotation * body.com
    tensor = motion.rotation * body.inertia_com * wp.transpose(motion.rotation)
    moment = wp.vec3d()
    acceleration = wp.vec3d()
    if compute_coriolis:
        omega = angular_part(motion.velocity)
        velocity = linear_part(point_column(motion.velocity, position))
        acceleration = linear_part(point_column(motion.bias, position)) + wp.cross(
            omega, velocity
        )
        moment = tensor * angular_part(motion.bias) + wp.cross(omega, tensor * omega)
    bias = num_dofs * num_dofs
    for a in range(num_dofs):
        first = point_column(path.columns[world, node, a], position)
        linear = linear_part(first)
        angular = angular_part(first)
        if compute_gravity:
            data.terms[world, bias + num_dofs + a] -= body.mass * wp.dot(
                linear, gravity
            )
        if compute_coriolis:
            data.terms[world, bias + a] += body.mass * wp.dot(
                linear, acceleration
            ) + wp.dot(angular, moment)
        if compute_inertia:
            for b in range(a + 1):
                second = point_column(path.columns[world, node, b], position)
                value = body.mass * wp.dot(linear, linear_part(second)) + wp.dot(
                    angular, tensor * angular_part(second)
                )
                data.terms[world, a * num_dofs + b] += value
                if b != a:
                    data.terms[world, b * num_dofs + a] += value
