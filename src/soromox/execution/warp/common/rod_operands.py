"""Spatial rod arrays shared by the forward and recorded Warp paths."""

import equinox as eqx
from jax import Array

from soromox.execution.types import GVSStrainOperands


class RodOperands(eqx.Module):
    """Fixed base joint, strain, quadrature, inertia and gravity arrays."""

    num_segments: int = eqx.field(static=True)
    num_dofs: int = eqx.field(static=True)
    max_dof: int = eqx.field(static=True)
    num_cells: int = eqx.field(static=True)
    block_dim: int = eqx.field(static=True)
    joint_basis: Array
    joint_reference: Array
    joint_local_to_global: Array
    joint_global_to_local: Array
    link_local_to_global: Array
    link_global_to_local: Array
    active_dofs_per_segment: Array
    link_basis_z1_values: Array
    link_basis_z2_values: Array
    link_basis_rows: Array
    link_reference_z1: Array
    link_reference_z2: Array
    segment_lengths: Array
    cell_widths: Array
    weighted_inertias: Array
    gravity_base: Array

    strain_parameterization: GVSStrainOperands | None = None


class FloatingRodOperands(eqx.Module):
    """Rod arrays with spatial base velocities and gravity in the world frame."""

    num_segments: int = eqx.field(static=True)
    num_internal_dofs: int = eqx.field(static=True)
    num_velocities: int = eqx.field(static=True)
    max_dof: int = eqx.field(static=True)
    num_cells: int = eqx.field(static=True)
    block_dim: int = eqx.field(static=True)
    joint_basis: Array
    joint_reference: Array
    joint_local_to_global: Array
    joint_global_to_local: Array
    link_local_to_global: Array
    link_global_to_local: Array
    active_dofs_per_segment: Array
    link_basis_z1_values: Array
    link_basis_z2_values: Array
    link_basis_rows: Array
    link_reference_z1: Array
    link_reference_z2: Array
    segment_lengths: Array
    cell_widths: Array
    weighted_inertias: Array
    gravity_world: Array

    strain_parameterization: GVSStrainOperands | None = None
