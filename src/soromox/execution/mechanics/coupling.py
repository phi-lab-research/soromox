"""Resolve passive joint couplings for recursive integration."""

from dataclasses import dataclass

import numpy as np

from ...model import JointImpedance, Model


@dataclass(frozen=True)
class JointImpedanceModes:
    """Represent forces between distinct joint blocks in independent modes.

    Attributes:
        mode_matrix: Rows U with U.T @ U = h D + h² K for the coupled elements.
        modal_spring_coefficients: Coefficients mapping joint position to modal spring load.
        modal_preload: Modal spring load at zero position.
        uncoupled_joint_impedance: Joint coefficients remaining inside tree elimination.
    """

    mode_matrix: np.ndarray
    modal_spring_coefficients: np.ndarray
    modal_preload: np.ndarray
    uncoupled_joint_impedance: np.ndarray


def has_joint_coupling(element: JointImpedance) -> bool:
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


def compute_joint_impedance_modes(
    model: Model, dt: float
) -> JointImpedanceModes | None:
    """Factor constant impedance matrices once at integrator binding.

    Separate spring and damper square roots preserve zero modes and distinct
    rest positions. Rotate their stacked rows together so overlapping elements
    need only one response per independent direction. The resulting force is
    U.T @ (modal_preload - modal_spring_coefficients @ q - U @ v / dt - U @ a).

    Args:
        model: Discretized mechanism with scalar joint targets.
        dt: Positive integration step in seconds.

    Returns:
        Constant modal coefficients or None when all loads are local.
    """
    mode_matrix, modal_spring_coefficients, modal_preload = [], [], []
    for element in model.spec.passive_elements:
        if not isinstance(element, JointImpedance) or not has_joint_coupling(element):
            continue
        indices = [model[j].layout.v.start for j in element.joints]
        for is_spring, matrix in ((True, element.stiffness), (False, element.damping)):
            eigenvalues, eigenvectors = np.linalg.eigh(matrix)
            active = eigenvalues > 0
            if not active.any():
                continue
            matrix_root = (
                np.sqrt(eigenvalues[active])[:, None] * eigenvectors[:, active].T
            )
            rows = np.zeros((len(matrix_root), model.num_generalized_velocities))
            rows[:, indices] = matrix_root
            mode_matrix.append(rows * (dt if is_spring else np.sqrt(dt)))
            modal_spring_coefficients.append(
                rows / dt if is_spring else np.zeros_like(rows)
            )
            modal_preload.append(
                matrix_root @ element.rest / dt
                if is_spring
                else np.zeros(len(matrix_root))
            )
    if not mode_matrix:
        return None
    stacked = np.vstack(mode_matrix)
    left_vectors, singular_values, _ = np.linalg.svd(stacked, full_matrices=False)
    # Discard only directions below the numerical rank of the stacked matrix.
    keep = (
        singular_values > singular_values[0] * max(stacked.shape) * np.finfo(float).eps
    )
    projection = left_vectors[:, keep].T
    return JointImpedanceModes(
        projection @ stacked,
        projection @ np.vstack(modal_spring_coefficients),
        projection @ np.concatenate(modal_preload),
        assemble_joint_impedance(model, exclude_coupled_elements=True),
    )


def assemble_joint_impedance(
    model: Model, *, exclude_coupled_elements: bool = False
) -> np.ndarray:
    """Assemble physical spring preload, stiffness and damping in joint order.

    Args:
        model: Supported built mechanism.
        exclude_coupled_elements: Exclude elements represented by the coupled effort solve.

    Returns:
        Rows containing preload and two dense coupling matrices.
    """
    num_dofs = model.num_generalized_velocities
    out = np.zeros((num_dofs, 1 + 2 * num_dofs))
    for element in model.spec.passive_elements:
        if isinstance(element, JointImpedance):
            if exclude_coupled_elements and has_joint_coupling(element):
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
