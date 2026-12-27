"""Constitutive, controller and energy observables."""

from __future__ import annotations

from typing import Any

import numpy as np

from ...model import Frame, FrameBinding, Link, Model
from ..arrays import Parameters, State
from ..queries import ErrorPolicy, Query, UnsupportedQueryError
from .serial import Builder

OPERATIONS = (
    "stiffness_matrix",
    "damping_matrix",
    "coriolis_matrix",
    "elastic_force",
    "damping_force",
    "kinetic_energy",
    "gravitational_energy",
    "elastic_energy",
    "potential_energy",
    "total_energy",
    "strain",
)


def strain_map(model: Model, target: Frame, worlds: int) -> tuple[Link, np.ndarray]:
    """Resolve a frame to its reference field and scalar basis weights.

    Args:
        model: Selected homogeneous model.
        target: Sample frame on a rod.
        worlds: Local world count.

    Returns:
        Resolved link and basis of shape (*grid, 6, link coordinates).
        The first grid axis contains one shared row or one row per world.

    Raises:
        TypeError: If the target has no owning frame.
        UnsupportedQueryError: If the target is not a supported rod location.
        ValueError: If the coordinate rows do not match the world count.
    """
    if not isinstance(target, Frame) or target.owner is None:
        raise TypeError("Expected a rod frame")
    link = model[target.owner]
    if (
        not isinstance(link, Link)
        or link.length is None
        or target.binding
        not in (FrameBinding.BASE, FrameBinding.TIP, FrameBinding.FRACTION)
    ):
        raise UnsupportedQueryError(
            "Sample strain at a rod base, tip or fractional coordinate"
        )
    grid = np.atleast_1d(
        target.coordinate
        if target.coordinate is not None
        else float(target.binding == FrameBinding.TIP)
    )
    if grid.shape[0] not in (1, worlds):
        raise ValueError("Frame world count mismatch")
    choice = link.layout.spatial_discretization
    basis = np.zeros((*grid.shape, 6, choice.num_coordinates))
    if choice.basis is not None:
        degree = choice.basis.order
        width = choice.num_coordinates // choice.cells
        components = Builder(model, worlds).components[link.layout.v]
        cell = np.minimum((grid * choice.cells).astype(int), choice.cells - 1)
        values = np.polynomial.legendre.legvander(
            2 * (grid * choice.cells - cell) - 1, degree
        )
        for j, axis in enumerate(components):
            basis[..., axis, j] = (cell == j // width) * values[..., j % (degree + 1)]
    return link, basis


class Observable(Query):
    """Evaluate one physical quantity in the native backend."""

    def __call__(
        self, params: Parameters, state: State, *, errors: ErrorPolicy = "raise"
    ) -> Any:
        """Evaluate a force, matrix or energy.

        Args:
            params: Physical fields.
            state: Mechanical state.
            errors: Raise or return diagnostics.

        Returns:
            Native array with optional status.
        """
        return self._sample(params, state, None, errors)

    def _sample(
        self,
        params: Parameters,
        state: State,
        target: Frame | None,
        errors: ErrorPolicy,
    ) -> Any:
        """Validate ownership before dispatch.

        Args:
            params: Physical inputs.
            state: Mechanical state.
            target: Optional strain samples.
            errors: Raise or return diagnostics.

        Returns:
            Value and optional status.
        """
        if (
            errors not in ("raise", "return")
            or params.runtime is not self.runtime
            or state.runtime is not self.runtime
        ):
            raise ValueError("Check runtime and error policy")
        value, status = self.evaluate(self.runtime, self.name, params, state, target)
        if errors == "return":
            return value, status
        status.raise_if_failed()
        return value


class Strain(Observable):
    """Sample strain on a backbone."""

    def __call__(
        self,
        params: Parameters,
        state: State,
        target: Frame,
        *,
        errors: ErrorPolicy = "raise",
    ) -> Any:
        """Evaluate a reference strain plus its increment.

        Args:
            params: Physical inputs.
            state: Mechanical state.
            target: Link frame or fractional grid.
            errors: Raise or return diagnostics.

        Returns:
            Strain in material axes with shape (worlds, *samples, 6).
            Angular strain in rad/m precedes dimensionless translational
            strain. With errors="return", status follows the strain array.
        """
        return self._sample(params, state, target, errors)
