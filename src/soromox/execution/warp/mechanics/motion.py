# ruff: noqa: UP018
"""Store and transport spatial and planar motion for Warp mechanics."""

from typing import Any

import warp as wp

from ...mechanics import traversal
from ..math.lie_algebra import se2, se3, so3
from ..math.spatial import (
    Vec6d,
    angular_part,
    linear_part,
    planar_components,
    spatial_components,
)
from .magnus import Samples
from .strain_basis import StrainBasisTable


@wp.struct
class SpatialMotion:
    """Pose and motion propagated along a traversal.

    Attributes:
        rotation: Rotation from the node frame to its reference frame.
        position: Node origin in reference axes, in meters.
        velocity: Spatial velocity with angular components first.
        bias_acceleration: Spatial acceleration at zero generalized acceleration.
    """

    rotation: wp.mat33d
    position: wp.vec3d
    velocity: Vec6d
    bias_acceleration: Vec6d


@wp.struct
class PlanarMotion:
    """In-plane motion retained between traversal and inertia projection.

    Attributes:
        rotation: Cosine and sine, avoiding an inverse angle conversion.
        position: In-plane position in meters.
        velocity: Angular z and linear xy spatial velocity.
        bias_acceleration: Angular z and linear xy spatial bias acceleration.
    """

    rotation: wp.vec2d
    position: wp.vec2d
    velocity: wp.vec3d
    bias_acceleration: wp.vec3d


@wp.struct
class StrainIncrement:
    """Shared input for all velocity columns of one variable strain increment.

    Attributes:
        samples: Gauss strains and material interval.
        xi: Exponential coordinates.
        coefficients: Left Jacobian coefficients, with a spare planar component.
    """

    samples: Samples
    xi: Vec6d
    coefficients: wp.vec4d


@wp.struct
class MotionWorkspace:
    """Traversal and motion storage for dense and recursive solves on CPU and CUDA.

    Both devices use the same poses and velocity columns. CUDA also stages
    variable strain increments for parallel evaluation of the columns.
    Serial traversal uses empty arrays for those tasks and increments.

    Attributes:
        active_dof_ranges: Active column count and optional index offset per node.
        active_velocity_dofs: Column indices for paths with gaps in velocity order.
        strain_columns: CUDA tasks with node, global coordinate and increment slot.
        strain_slots: Shared increment slot per node, negative for serial columns.
        strain_increments: Variable strain geometry by slot and world.
        steps: Parent indices, motion kinds and local coordinate slices.
        reference_abscissas: Reference endpoints in meters or link fractions, indexed by world and node.
        strain_basis: Shared strain component maps and mode values.
        targets: Output node indices in query order.
        poses: Writable motion records by world and node.
        motion_columns: Spatial velocity columns by world, node and coordinate.
        planar_poses: Compact alternative to poses for planar mechanisms.
        planar_columns: Compact dense columns for planar projection.
        recursive: Whether to retain relative columns for force recursion.
        mount_position: Fixed world translation removed from the root mount.
        translation_node: Free, planar or sliding root increment, or zero.
        root_displacements: Removed translation in mount axes for closure frames.
    """

    active_dof_ranges: wp.array[wp.vec2i]
    active_velocity_dofs: wp.array[int]
    strain_columns: wp.array[wp.vec3i]
    strain_slots: wp.array[int]
    strain_increments: wp.array2d[StrainIncrement]
    steps: wp.array2d[wp.float64]
    reference_abscissas: wp.array2d[wp.float64]
    strain_basis: StrainBasisTable
    targets: wp.array[int]
    poses: wp.array2d[SpatialMotion]
    motion_columns: wp.array3d[Vec6d]
    planar_poses: wp.array2d[PlanarMotion]
    planar_columns: wp.array3d[wp.vec3d]
    recursive: bool
    mount_position: wp.vec3d
    translation_node: int
    root_displacements: wp.array[wp.vec3d]


@wp.func
def reference_origin(motion: MotionWorkspace, world: int) -> wp.vec3d:
    """Restore the world origin of the recursive reference frame.

    Args:
        motion: Composed motion with closure targets.
        world: Local world index.

    Returns:
        World position of the reference point used for spatial columns.
    """
    origin = motion.mount_position
    node = motion.translation_node
    if node > 0:
        parent = int(motion.steps[node, traversal.PARENT])
        origin += (
            motion.poses[world, parent].rotation * motion.root_displacements[world]
        )
    return origin


@wp.func
def spatial_vector(angular: wp.vec3d, linear: wp.vec3d) -> Vec6d:
    """Pack angular and linear components.

    Args:
        angular: Angular vector.
        linear: Linear vector.

    Returns:
        Angular first spatial vector.
    """
    return Vec6d(angular[0], angular[1], angular[2], linear[0], linear[1], linear[2])


@wp.func
def transport(frame: SpatialMotion, value: Vec6d) -> Vec6d:
    """Apply the spatial adjoint from a local frame to the reference origin.

    Args:
        frame: Pose relative to the traversal origin.
        value: Local screw.

    Returns:
        Screw about the reference origin in world axes.
    """
    angular = frame.rotation * angular_part(value)
    return spatial_vector(
        angular, frame.rotation * linear_part(value) + wp.cross(frame.position, angular)
    )


@wp.func
def compose_velocity_and_bias_acceleration(
    base: SpatialMotion, local_velocity: Vec6d, local_bias_acceleration: Vec6d
) -> tuple[Vec6d, Vec6d]:
    """Transport a relative twist and its bias acceleration into the reference frame.

    Args:
        base: Parent motion in the reference frame.
        local_velocity: Relative spatial twist in parent axes.
        local_bias_acceleration: Relative twist rate at zero generalized acceleration.

    Returns:
        Child spatial velocity and bias acceleration about the reference origin.
    """
    relative_velocity = transport(base, local_velocity)
    bias_acceleration = (
        base.bias_acceleration
        + transport(base, local_bias_acceleration)
        + se3.bracket(base.velocity, relative_velocity)
    )
    return base.velocity + relative_velocity, bias_acceleration


@wp.func
def point_column(value: Vec6d, position: wp.vec3d) -> Vec6d:
    """Shift a spatial column to a moving point.

    Args:
        value: World screw at the origin.
        position: Point in world axes.

    Returns:
        Angular and linear velocity at the point.
    """
    return spatial_vector(
        angular_part(value),
        linear_part(value) + wp.cross(angular_part(value), position),
    )


@wp.func
def rotate(rotation: wp.vec2d, vector: wp.vec2d) -> wp.vec2d:
    """Rotate a vector in the plane.

    Args:
        rotation: Cosine and sine of the rotation.
        vector: Vector in local axes.

    Returns:
        Vector in parent axes.
    """
    return wp.vec2d(
        rotation[0] * vector[0] - rotation[1] * vector[1],
        rotation[1] * vector[0] + rotation[0] * vector[1],
    )


@wp.func
def point_column(  # noqa: F811 - Warp overload
    value: wp.vec3d, displacement: wp.vec2d
) -> wp.vec3d:
    """Move the reference point of a motion column.

    Args:
        value: Angular z and linear xy components.
        displacement: Vector from the old reference point to the new one.

    Returns:
        Motion column at the new reference point.
    """
    return wp.vec3d(
        value[0],
        value[1] - value[0] * displacement[1],
        value[2] + value[0] * displacement[0],
    )


@wp.func
def transport(  # noqa: F811 - Warp overload
    frame: PlanarMotion, value: wp.vec3d
) -> wp.vec3d:
    """Express a local motion column about the world origin.

    Args:
        frame: Parent motion.
        value: Local velocity about the parent origin.

    Returns:
        Velocity in world axes.
    """
    linear = rotate(frame.rotation, wp.vec2d(value[1], value[2]))
    return point_column(wp.vec3d(value[0], linear[0], linear[1]), -frame.position)


@wp.func
def compose(
    base: PlanarMotion, local: PlanarMotion, compute_bias: bool
) -> PlanarMotion:
    """Compose an increment with its parent.

    Args:
        base: Parent motion.
        local: Relative motion.
        compute_bias: Include velocities and convective acceleration.

    Returns:
        Motion in world axes.
    """
    result = PlanarMotion()
    result.rotation = rotate(base.rotation, local.rotation)
    result.position = base.position + rotate(base.rotation, local.position)
    if compute_bias:
        relative = transport(base, local.velocity)
        result.velocity = base.velocity + relative
        result.bias_acceleration = (
            base.bias_acceleration
            + transport(base, local.bias_acceleration)
            + se2.bracket(base.velocity, relative)
        )
    return result


@wp.func
def compose(  # noqa: F811 - Warp overload
    base: SpatialMotion, local: SpatialMotion, compute_bias: bool
) -> SpatialMotion:
    """Compose a spatial increment with its parent.

    Args:
        base: Parent motion.
        local: Relative motion.
        compute_bias: Include velocity and convective acceleration.

    Returns:
        Motion in world axes.
    """
    current = SpatialMotion()
    current.rotation = base.rotation * local.rotation
    current.position = base.position + base.rotation * local.position
    if compute_bias:
        velocity, bias = compose_velocity_and_bias_acceleration(
            base, local.velocity, local.bias_acceleration
        )
        current.velocity = velocity
        current.bias_acceleration = bias
    return current


@wp.func
def store_motion(
    workspace: MotionWorkspace, world: int, node: int, value: SpatialMotion
) -> None:
    """Store a node using the layout selected at binding.

    Args:
        workspace: Motion buffers.
        world: Local world index.
        node: Traversal index.
        value: Composed or relative motion.

    Returns:
        None. Writes the motion to the selected node.
    """
    if workspace.planar_poses.shape[0] == 0:
        workspace.poses[world, node] = value
    else:
        out = PlanarMotion()
        out.rotation = wp.vec2d(value.rotation[0, 0], value.rotation[1, 0])
        out.position = wp.vec2d(value.position[0], value.position[1])
        out.velocity = planar_components(value.velocity)
        out.bias_acceleration = planar_components(value.bias_acceleration)
        workspace.planar_poses[world, node] = out


@wp.func
def load_motion(workspace: MotionWorkspace, world: int, node: int) -> SpatialMotion:
    """Read a traversal node in common spatial axes.

    Args:
        workspace: Motion buffers.
        world: Local world index.
        node: Traversal index.

    Returns:
        Relative or composed motion at the node.
    """
    if workspace.planar_poses.shape[0] == 0:
        return workspace.poses[world, node]
    value = workspace.planar_poses[world, node]
    out = SpatialMotion()
    c = value.rotation[0]
    s = value.rotation[1]
    z = wp.float64(0.0)
    out.rotation = so3.from_planar_rotation(wp.mat22d(c, -s, s, c))
    out.position = wp.vec3d(value.position[0], value.position[1], z)
    out.velocity = spatial_components(value.velocity)
    out.bias_acceleration = spatial_components(value.bias_acceleration)
    return out


@wp.func
def load_column(
    workspace: MotionWorkspace, world: int, node: int, column: int
) -> Vec6d:
    """Load one velocity column at a traversal node.

    Args:
        workspace: Motion buffers.
        world: Local world index.
        node: Traversal index.
        column: Active coordinate index.

    Returns:
        Spatial column in the selected reference frame.
    """
    if workspace.planar_columns.shape[0] > 0:
        return spatial_components(workspace.planar_columns[world, node, column])
    return workspace.motion_columns[world, node, column]


@wp.func
def store_column(
    workspace: MotionWorkspace, world: int, node: int, column: int, value: Vec6d
) -> None:
    """Write one velocity column in the selected layout.

    Args:
        workspace: Motion buffers.
        world: Local world index.
        node: Traversal index.
        column: Active coordinate index.
        value: Motion about the reference origin.

    Returns:
        None. Writes the column to the selected node.
    """
    if workspace.planar_columns.shape[0] > 0:
        workspace.planar_columns[world, node, column] = planar_components(value)
    else:
        workspace.motion_columns[world, node, column] = value


@wp.func
def column_count(workspace: MotionWorkspace) -> int:
    """Read the number of stored directions per node.

    Args:
        workspace: Dense or recursive motion workspace.

    Returns:
        Width of the allocated column array.
    """
    return workspace.planar_columns.shape[2] + workspace.motion_columns.shape[2]


def motion_columns(workspace: MotionWorkspace) -> wp.array:
    """Select the allocated column array when binding a launch.

    Args:
        workspace: Motion buffers of the group.

    Returns:
        Planar or spatial columns in the group's layout.
    """
    return (
        workspace.planar_columns
        if workspace.planar_columns is not None
        else workspace.motion_columns
    )


@wp.func
def block_columns(workspace: MotionWorkspace, vectors: wp.array2d[Any]) -> Any:
    """Select motion columns with the same axes as a recursive block.

    Args:
        workspace: Motion buffers for this model.
        vectors: Typed boundary storage.

    Returns:
        Local velocity columns with three or six components.
    """
    if wp.static(len(vectors.dtype) == 3):
        return workspace.planar_columns
    else:
        return workspace.motion_columns
