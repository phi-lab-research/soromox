"""Storage and base composition for native forward launches."""

import numpy as np
import warp as wp

from . import floating_kinematics as floating


def array(value, device):
    """Copy a model constant to a contiguous Warp array.

    Args:
        value: Integer indices or real model coefficients.
        device: Target Warp device.

    Returns:
        INT32 indices or FP64 coefficients owned by the evaluator.
    """
    values = np.asarray(value)
    dtype = wp.int32 if values.dtype.kind in "biu" else wp.float64
    return wp.array(np.ascontiguousarray(values), dtype=dtype, device=device)


def material_points(points, length):
    """Validate reference distances and copy them for later recordings.

    Args:
        points: One-dimensional sequence of distances in meters.
        length: Total reference length in meters.

    Returns:
        An independent FP64 vector with both endpoints included in the domain.

    Raises:
        ValueError: If the vector is empty or a distance is invalid.
    """
    values = np.array(points, dtype=np.float64)
    if (
        values.ndim != 1
        or not values.size
        or not np.isfinite(values).all()
        or np.any(values < 0)
        or np.any(values > length)
    ):
        raise ValueError("Material points must be finite and inside the reference rod")
    return values


def named_workspace(shapes, device):
    """Allocate a named set of FP64 scratch arrays in launcher order.

    Args:
        shapes: Ordered mapping from buffer names to dimensions.
        device: Target Warp device.

    Returns:
        A mapping from each name to its allocated array.
    """
    return {
        name: wp.empty(shape, dtype=wp.float64, device=device)
        for name, shape in shapes.items()
    }


def workspace(shapes, device):
    """Allocate forward scratch buffers in launcher argument order.

    Args:
        shapes: Ordered mapping of buffer names to dimensions.
        device: Target Warp device.

    Returns:
        Tuple of FP64 Warp arrays.
    """
    return tuple(named_workspace(shapes, device).values())


def chain_workspace(shapes, device, *, jacobians_only=False):
    """Allocate the internal chain buffers in launcher order.

    Args:
        shapes: Dynamics pipeline dimensions for the prepared batch.
        device: Target Warp device.
        jacobians_only: Allocate just the two Jacobian buffers when the
            chain keeps velocity, acceleration and gravity in registers.

    Returns:
        Tuple of scratch arrays excluding the three caller-owned outputs.
    """
    scratch = shapes.chain_outputs()
    if jacobians_only:
        scratch = {key: scratch[key] for key in ("jacobian_first", "jacobian_second")}
    else:
        for key in ("inertia", "coriolis_qd", "gravity_force"):
            del scratch[key]
    return workspace(scratch, device)


def compose(launch, shapes, operation, planar, block_dim, device):
    """Add floating base composition to a relative kinematics launch.

    Args:
        launch: Relative pose or combined pose and Jacobian evaluator.
        shapes: Relative kinematics buffer dimensions.
        operation: Requested world outputs.
        planar: Whether to compose planar poses.
        block_dim: Spatial kernel block size.
        device: Target Warp device.

    Returns:
        Callable accepting full coordinates, distances and world outputs.
    """
    functions = (
        (
            floating.launch_planar_floating_pose_composition,
            floating.launch_planar_floating_jacobian_composition,
            floating.launch_planar_floating_kinematics_composition,
        )
        if planar
        else (
            floating.launch_homogeneous_spatial_floating_pose_composition,
            floating.launch_homogeneous_spatial_floating_jacobian_composition,
            floating.launch_homogeneous_spatial_floating_kinematics_composition,
        )
    )
    transform = functions[("pose", "jacobian", "both").index(operation)]
    relative = (wp.empty(shapes.pose_output(), dtype=wp.float64, device=device),)
    if operation != "pose":
        relative += (
            wp.empty(shapes.jacobian_output(), dtype=wp.float64, device=device),
        )
    extra = () if planar or operation == "pose" else (block_dim,)
    prefix = 3 if planar else 7

    def evaluate(joint_q, s, outputs):
        """Compose internal kinematics with the base pose.

        Args:
            joint_q: Full configurations.
            s: Sample distances in meters.
            outputs: Selected world quantities.

        Returns:
            None. Writes world quantities into outputs.
        """
        launch(joint_q[:, prefix:], s, relative)
        transform(joint_q[:, :prefix], *relative, *extra, *outputs)

    return evaluate
