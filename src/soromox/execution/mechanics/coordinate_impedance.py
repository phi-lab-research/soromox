"""Resolve passive coordinate impedance for recursive integration."""

from dataclasses import dataclass

import numpy as np

from ...model import CoordinateImpedance, Model


@dataclass(frozen=True)
class CoordinateImpedanceDecomposition:
    """Represent forces between distinct coordinate blocks in independent directions.

    Attributes:
        impedance_factor: Rows U with U.T @ U = h D + h² K for the coupled elements.
        projected_spring_coefficients: Coefficients mapping joint position to projected spring load.
        projected_preload: Projected spring load at zero position.
        local_coordinate_impedance: Coordinate coefficients remaining inside tree elimination.
    """

    impedance_factor: np.ndarray
    projected_spring_coefficients: np.ndarray
    projected_preload: np.ndarray
    local_coordinate_impedance: np.ndarray


def has_coupled_coordinates(element: CoordinateImpedance) -> bool:
    """Check whether an element links different scalar joints.

    Args:
        element: Validated impedance in the element's coordinate order.

    Returns:
        Whether any stiffness or damping entry lies outside the diagonal.
    """
    return any(
        np.any(matrix != np.diag(np.diag(matrix)))
        for matrix in (element.stiffness, element.damping)
    )


def decompose_coordinate_impedance(
    model: Model, dt: float
) -> CoordinateImpedanceDecomposition | None:
    """Factor constant impedance matrices once at integrator binding.

    Separate spring and damper square roots preserve zero modes and distinct
    rest positions. Rotate their stacked rows together so overlapping elements
    need only one response per independent direction. The resulting force is
    U.T @ (projected_preload - projected_spring_coefficients @ q - U @ v / dt - U @ a).

    Args:
        model: Discretized mechanism with scalar joint targets.
        dt: Positive integration step in seconds.

    Returns:
        Constant projected coefficients or None when all loads are local.
    """
    impedance_factor, projected_spring_coefficients, projected_preload = [], [], []
    for element in model.spec.passive_elements:
        if not isinstance(element, CoordinateImpedance) or not has_coupled_coordinates(
            element
        ):
            continue
        indices = [model[j].layout.v.start for j in element.coordinates]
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
            impedance_factor.append(rows * (dt if is_spring else np.sqrt(dt)))
            projected_spring_coefficients.append(
                rows / dt if is_spring else np.zeros_like(rows)
            )
            projected_preload.append(
                matrix_root @ element.rest / dt
                if is_spring
                else np.zeros(len(matrix_root))
            )
    if not impedance_factor:
        return None
    stacked = np.vstack(impedance_factor)
    left_vectors, singular_values, _ = np.linalg.svd(stacked, full_matrices=False)
    # Discard only directions below the numerical rank of the stacked matrix.
    keep = (
        singular_values > singular_values[0] * max(stacked.shape) * np.finfo(float).eps
    )
    projection = left_vectors[:, keep].T
    return CoordinateImpedanceDecomposition(
        projection @ stacked,
        projection @ np.vstack(projected_spring_coefficients),
        projection @ np.concatenate(projected_preload),
        assemble_coordinate_impedance(model, exclude_coupled_elements=True),
    )


def assemble_coordinate_impedance(
    model: Model, *, exclude_coupled_elements: bool = False
) -> np.ndarray:
    """Assemble physical spring preload, stiffness and damping in generalized velocity order.

    Args:
        model: Supported built mechanism.
        exclude_coupled_elements: Exclude elements represented by the coupled effort solve.

    Returns:
        One row per generalized velocity with preload, stiffness and damping.
        Coordinates outside the selected scalar joints have zero entries.
    """
    num_dofs = model.num_generalized_velocities
    out = np.zeros((num_dofs, 1 + 2 * num_dofs))
    for element in model.spec.passive_elements:
        if isinstance(element, CoordinateImpedance):
            if exclude_coupled_elements and has_coupled_coordinates(element):
                continue
            velocity_indices = np.array(
                [model[j].layout.v.start for j in element.coordinates]
            )
            out[velocity_indices, 0] += np.asarray(element.stiffness) @ element.rest
            out[np.ix_(velocity_indices, velocity_indices + 1)] += element.stiffness
            out[np.ix_(velocity_indices, velocity_indices + num_dofs + 1)] += (
                element.damping
            )
    return out
