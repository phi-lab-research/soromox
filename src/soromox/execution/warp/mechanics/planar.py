"""Compact planar increments, motion transport and point velocities."""

import warp as wp

from ..math.lie_algebra import se2
from ..math.spatial import planar_components
from .magnus import Samples
from .motion import PlanarMotion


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
def shift(value: wp.vec3d, displacement: wp.vec2d) -> wp.vec3d:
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
def transport(base: PlanarMotion, column: wp.vec3d) -> wp.vec3d:
    """Express a local motion column about the world origin.

    Args:
        base: Parent motion.
        column: Local velocity about the parent origin.

    Returns:
        Velocity in world axes.
    """
    linear = rotate(base.rotation, wp.vec2d(column[1], column[2]))
    return shift(wp.vec3d(column[0], linear[0], linear[1]), -base.position)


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
def increment(samples: Samples) -> wp.vec3d:
    """Evaluate a fourth order planar Magnus increment.

    Args:
        samples: Strain at both Gauss nodes and physical span.

    Returns:
        Exponential coordinates in the plane.
    """
    left = planar_components(samples.left)
    right = planar_components(samples.right)
    h = samples.length
    return (left + right) * (h * wp.float64(0.5)) + se2.bracket(left, right) * (
        h * h * wp.float64(0.14433756729740643)
    )


@wp.func
def direction(samples: Samples, left: wp.vec3d, right: wp.vec3d) -> wp.vec3d:
    """Evaluate a planar Magnus direction.

    Args:
        samples: Strains and physical span.
        left: First strain direction.
        right: Second strain direction.

    Returns:
        Derivative of the planar exponential coordinates.
    """
    h = samples.length
    return (left + right) * (h * wp.float64(0.5)) + (
        se2.bracket(left, planar_components(samples.right))
        + se2.bracket(planar_components(samples.left), right)
    ) * (h * h * wp.float64(0.14433756729740643))
