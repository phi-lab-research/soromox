"""Spatial rod arrays shared by the forward and recorded Warp paths."""

from dataclasses import dataclass

import equinox as eqx
from jax import Array
from numpy.typing import ArrayLike


class RodOperands(eqx.Module):
    """Fixed base joint, strain, quadrature, inertia and gravity arrays."""

    num_segments: int = eqx.field(static=True)
    num_cells: int = eqx.field(static=True)
    num_dofs: int = eqx.field(static=True)
    max_dof: int = eqx.field(static=True)
    block_dim: int = eqx.field(static=True)

    segment_lengths: Array
    cell_widths: Array

    joint_local_to_global: Array
    joint_global_to_local: Array
    link_local_to_global: Array
    link_global_to_local: Array
    active_dofs_per_segment: Array

    joint_basis: Array
    joint_reference: Array
    link_basis_rows: Array
    link_basis_z1_values: Array
    link_basis_z2_values: Array
    link_reference_z1: Array
    link_reference_z2: Array

    weighted_inertias: Array
    gravity_base: Array


class FloatingRodOperands(eqx.Module):
    """Rod arrays with spatial base velocities and gravity in the world frame."""

    num_segments: int = eqx.field(static=True)
    num_cells: int = eqx.field(static=True)
    num_internal_dofs: int = eqx.field(static=True)
    num_velocities: int = eqx.field(static=True)
    max_dof: int = eqx.field(static=True)
    block_dim: int = eqx.field(static=True)

    segment_lengths: Array
    cell_widths: Array

    joint_local_to_global: Array
    joint_global_to_local: Array
    link_local_to_global: Array
    link_global_to_local: Array
    active_dofs_per_segment: Array

    joint_basis: Array
    joint_reference: Array
    link_basis_rows: Array
    link_basis_z1_values: Array
    link_basis_z2_values: Array
    link_reference_z1: Array
    link_reference_z2: Array

    weighted_inertias: Array
    gravity_world: Array


@dataclass(frozen=True, slots=True)
class RodKinematicsOperands:
    """Model constants for sampling a recorded spatial rod.

    Attributes:
        base_transform: Initial homogeneous transform in the sampling frame.
        integration_points: Normalized cell boundaries per segment, including zero.
        basis_type_index: Basis family identifier for each segment.
        basis_active_params: Active basis rows for each segment.
        basis_order_params: Polynomial or harmonic order for each strain row.
        magnus_points: Two normalized quadrature locations within a cell.
        scale_rotational_basis_by_length: Whether to divide angular basis values by segment length.
        global_eps: Threshold for the exponential map near zero rotation.
        tangent_eps: Threshold for the tangent operator near zero rotation.
        constant_strain: One constant basis per active row and a uniform reference strain.
    """

    base_transform: ArrayLike
    integration_points: ArrayLike
    basis_type_index: ArrayLike
    basis_active_params: ArrayLike
    basis_order_params: ArrayLike
    magnus_points: ArrayLike
    scale_rotational_basis_by_length: bool
    global_eps: float
    tangent_eps: float
    constant_strain: bool = False
