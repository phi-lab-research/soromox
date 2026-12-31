# ruff: noqa: UP018
"""Store and transport spatial and planar motion for Warp mechanics."""

import warp as wp

from ...mechanics import traversal
from ..math.lie_algebra import se3
from ..math.spatial import Vec6d, angular_part, linear_part
from .strain_basis import StrainBasisTable


@wp.struct
class Motion:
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
class MotionWorkspace:
    """Device traversal shared by the dense and recursive evaluations.

    Attributes:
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

    steps: wp.array2d[wp.float64]
    reference_abscissas: wp.array2d[wp.float64]
    strain_basis: StrainBasisTable
    targets: wp.array[int]
    poses: wp.array2d[Motion]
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
def transport(frame: Motion, value: Vec6d) -> Vec6d:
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
    base: Motion, local_velocity: Vec6d, local_bias_acceleration: Vec6d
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
        + se3._ad_action(base.velocity, relative_velocity)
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
def planar_components(value: Vec6d) -> wp.vec3d:
    """Restrict a spatial vector to the declared xy plane.

    Args:
        value: Angular and linear motion.

    Returns:
        Angular z followed by linear x and y.
    """
    return wp.vec3d(value[2], value[3], value[4])


@wp.func
def spatial_components(value: wp.vec3d) -> Vec6d:
    """Embed a planar velocity or acceleration in spatial axes.

    Args:
        value: Angular z followed by linear x and y.

    Returns:
        Six motion components with zero out-of-plane entries.
    """
    out = Vec6d()
    out[2] = value[0]
    out[3] = value[1]
    out[4] = value[2]
    return out


@wp.func
def store_motion(
    workspace: MotionWorkspace, world: int, node: int, value: Motion
) -> None:
    """Store a node using the layout selected at binding.

    Args:
        workspace: Motion buffers.
        world: Local world index.
        node: Traversal index.
        value: Composed or relative motion.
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
def load_motion(workspace: MotionWorkspace, world: int, node: int) -> Motion:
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
    out = Motion()
    c = value.rotation[0]
    s = value.rotation[1]
    z = wp.float64(0.0)
    out.rotation = wp.mat33d(c, -s, z, s, c, z, z, z, wp.float64(1.0))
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
