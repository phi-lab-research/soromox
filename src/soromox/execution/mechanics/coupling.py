"""Resolve passive joint couplings for recursive integration."""

from dataclasses import dataclass

import numpy as np

from ...model import JointImpedance, Model


@dataclass(frozen=True)
class JointCoupling:
    """Represent forces between distinct joint blocks in independent modes.

    Attributes:
        modes: Rows U with U.T @ U = h D + h² K for the coupled elements.
        elastic: Coefficients mapping joint position to modal spring load.
        preload: Modal spring load at zero position.
        local_impedance: Joint coefficients remaining inside tree elimination.
    """

    modes: np.ndarray
    elastic: np.ndarray
    preload: np.ndarray
    local_impedance: np.ndarray


def crosses_joints(element: JointImpedance) -> bool:
    """Check whether an element links different scalar joints.

    Args:
        element: Validated impedance in joint declaration order.

    Returns:
        Whether any stiffness or damping entry lies outside the diagonal.
    """
    return any(
        np.any(matrix != np.diag(np.diag(matrix)))
        for matrix in (element.stiffness, element.damping)
    )


def joint_coupling(model: Model, dt: float) -> JointCoupling | None:
    """Factor constant impedance matrices once at integrator binding.

    Separate spring and damper square roots preserve zero modes and distinct
    rest positions. Rotate their stacked rows together so overlapping elements
    need only one response per independent direction. The resulting force is
    U.T @ (preload - elastic @ q - U @ v / dt - U @ a).

    Args:
        model: Discretized mechanism with scalar joint targets.
        dt: Positive integration step in seconds.

    Returns:
        Constant modal coefficients or None when all loads are local.
    """
    modes, elastic, preload = [], [], []
    for element in model.spec.passive_elements:
        if not isinstance(element, JointImpedance) or not crosses_joints(element):
            continue
        indices = [model[j].layout.v.start for j in element.joints]
        for spring, matrix in ((True, element.stiffness), (False, element.damping)):
            values, vectors = np.linalg.eigh(matrix)
            active = values > 0
            if not active.any():
                continue
            root = np.sqrt(values[active])[:, None] * vectors[:, active].T
            rows = np.zeros((len(root), model.num_generalized_velocities))
            rows[:, indices] = root
            modes.append(rows * (dt if spring else np.sqrt(dt)))
            elastic.append(rows / dt if spring else np.zeros_like(rows))
            preload.append(root @ element.rest / dt if spring else np.zeros(len(root)))
    if not modes:
        return None
    stacked = np.vstack(modes)
    rotation, singular, _ = np.linalg.svd(stacked, full_matrices=False)
    # Discard only directions below the numerical rank of the stacked matrix.
    keep = singular > singular[0] * max(stacked.shape) * np.finfo(float).eps
    project = rotation[:, keep].T
    return JointCoupling(
        project @ stacked,
        project @ np.vstack(elastic),
        project @ np.concatenate(preload),
        joint_impedance(model, local_only=True),
    )


def joint_impedance(model: Model, *, local_only: bool = False) -> np.ndarray:
    """Assemble physical spring preload, stiffness and damping in joint order.

    Args:
        model: Supported built mechanism.
        local_only: Exclude elements represented by the coupled effort solve.

    Returns:
        Rows containing preload and two dense coupling matrices.
    """
    num_dofs = model.num_generalized_velocities
    out = np.zeros((num_dofs, 1 + 2 * num_dofs))
    for element in model.spec.passive_elements:
        if isinstance(element, JointImpedance):
            if local_only and crosses_joints(element):
                continue
            velocity_indices = np.array(
                [model[j].layout.v.start for j in element.joints]
            )
            out[velocity_indices, 0] += np.asarray(element.stiffness) @ element.rest
            out[np.ix_(velocity_indices, velocity_indices + 1)] += element.stiffness
            out[np.ix_(velocity_indices, velocity_indices + num_dofs + 1)] += (
                element.damping
            )
    return out
