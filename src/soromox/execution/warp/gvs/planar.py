"""Restrict an authored GVS rod to translation in XY and rotation around Z."""

from dataclasses import dataclass, field, fields

import numpy as np

from ..rod.operands import PlanarCellOperands
from .operands import GVSOperands, GVSOperandSource


@dataclass(frozen=True, eq=False)
class PlanarGVS:
    """An XY view of a GVS model with a fixed affine strain basis.

    Pass this view to WarpEvaluator. The source model owns the segment
    specifications, physical properties and quadrature. Its active link and
    joint twists must lie in the XY plane. A floating base adds (yaw, x, y)
    to both configuration and velocity. Forces are conjugate to those rates.

    Attributes:
        spatial: Original GVS model, also used for spatial reference queries.
        cells: Planar samples in angular, x, y order.
    """

    spatial: GVSOperandSource
    cells: PlanarCellOperands = field(init=False)
    is_planar = True
    _uses_fixed_strain_basis = True

    def __post_init__(self):
        if not self.spatial._uses_fixed_strain_basis:
            raise NotImplementedError("Planar GVS requires a fixed strain basis")
        if not np.allclose(
            np.asarray(self.spatial.g0)[2], [0, 0, 1, 0], atol=1e-12, rtol=0
        ):
            raise ValueError("Planar GVS requires a base pose in the XY plane")
        object.__setattr__(self, "cells", _project_cells(self.spatial))

    @property
    def floating_base(self):
        """Whether the base moves in the XY plane."""
        return self.cells.floating

    @property
    def num_coordinates(self):
        """Configuration width including the planar base."""
        return self.cells.num_velocities

    @property
    def num_velocities(self):
        """Velocity width including the planar base."""
        return self.cells.num_velocities

    @property
    def num_internal_dofs(self):
        """Number of joint and link coordinates."""
        return self.cells.num_internal_dofs

    @property
    def num_segments(self):
        """Number of joint and link pairs."""
        return self.cells.num_segments

    @property
    def segment_lengths(self):
        """Physical link lengths in metres."""
        return self.cells.segment_lengths


def _project_cells(model):
    """Restrict twists and the quadratic inertia form to (wz, vx, vy)."""
    source = GVSOperands.from_model(model, block_dim=1)
    args = {f.name: getattr(source, f.name) for f in fields(PlanarCellOperands)}
    rows = np.asarray(source.link_basis_rows)
    active = np.asarray(source.link_local_to_global) >= 0
    if np.any(active & ((rows < 2) | (rows > 4))):
        raise ValueError("Planar GVS link basis leaves the XY plane")
    args["link_basis_rows"] = np.where(active, rows - 2, -1)
    for name in (
        "joint_basis",
        "joint_reference",
        "link_reference_z1",
        "link_reference_z2",
    ):
        value = np.asarray(args[name])
        if name == "joint_basis":
            value = value.swapaxes(-2, -1)
        if not np.allclose(value[..., [0, 1, 5]], 0.0, atol=1e-12):
            raise ValueError(f"Planar GVS {name} leaves the XY plane")
        projected = value[..., 2:5]
        args[name] = projected.swapaxes(-2, -1) if name == "joint_basis" else projected
    inertia = np.asarray(source.weighted_inertias)
    if inertia.shape[-1] == 36:
        matrix = inertia.reshape(*inertia.shape[:-1], 6, 6)
        inertia = matrix[..., 2:5, 2:5].reshape(*inertia.shape[:-1], 9)
    else:
        inertia = inertia[..., 2:5]
    return PlanarCellOperands(
        **(
            args
            | {
                "gravity": np.asarray(source.gravity)[2:5],
                "weighted_inertias": inertia,
                "num_velocities": source.num_internal_dofs + 3 * int(source.floating),
            }
        )
    )
