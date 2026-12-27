"""Constant curvature angle weights for planar PCS samples."""

import numpy as np

from ..common.buffers import array


def planar_angle_map(model, samples, device):
    """Compute angle weights for the fixed base pose convention.

    Args:
        model: Planar PCS model with active curvature indices.
        samples: Reference distances from the base in meters.
        device: Warp device for the coefficient array.

    Returns:
        Per sample curvature weights and yaw offset, or None for floating bases.
    """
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
