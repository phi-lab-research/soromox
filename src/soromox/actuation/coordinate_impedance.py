"""Explicit spring/damper matrices on selected internal robot coordinates."""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array

from soromox.systems.params import BaseSystemParams, _as_eager_numpy

from .core import PassiveElement


class CoordinateImpedanceParams(BaseSystemParams):
    stiffness: Array
    damping: Array
    rest_configuration: Array

    def __check_init__(self):
        for name in ("stiffness", "damping", "rest_configuration"):
            object.__setattr__(self, name, jnp.asarray(getattr(self, name)))
        self.validate_for_update()

    def _normalize_replacement(self, name, value):
        return jnp.asarray(value)

    def validate_structure(self):
        n = self.rest_configuration.size
        if (
            self.rest_configuration.shape != (n,)
            or self.stiffness.shape != (n, n)
            or self.damping.shape != (n, n)
        ):
            raise ValueError(
                "Impedance requires (n,n) matrices and an (n,) rest configuration."
            )

    def validate_values(self):
        if not np.all(np.isfinite(_as_eager_numpy(self.rest_configuration))):
            raise ValueError("rest_configuration must be finite.")
        for name in ("stiffness", "damping"):
            matrix = _as_eager_numpy(getattr(self, name))
            if not np.all(np.isfinite(matrix)) or not np.allclose(matrix, matrix.T):
                raise ValueError(f"{name} must be finite and symmetric.")
            if matrix.size:
                eig = np.linalg.eigvalsh(matrix)
                tolerance = (
                    10
                    * matrix.shape[0]
                    * np.finfo(np.result_type(matrix.dtype, np.float32)).eps
                    * np.max(np.abs(eig))
                )
                if np.min(eig) < -tolerance:
                    raise ValueError(f"{name} must be positive semidefinite.")


class CoordinateImpedance(PassiveElement):
    """Coordinate-space stiffness/damping with explicit selection and rest state.

    Indices select internal coordinates, excluding floating-base coordinates.
    These matrices have coordinate-space units; they are not material moduli.
    """

    _params: CoordinateImpedanceParams
    coordinate_indices: tuple[int, ...] = eqx.field(static=True)

    def __init__(self, *, coordinate_indices, stiffness, damping, rest_configuration):
        self.coordinate_indices = tuple(coordinate_indices)
        if len(set(self.coordinate_indices)) != len(self.coordinate_indices) or any(
            not isinstance(i, int) or i < 0 for i in self.coordinate_indices
        ):
            raise ValueError("coordinate_indices must be unique nonnegative integers.")
        self._params = CoordinateImpedanceParams(stiffness, damping, rest_configuration)
        if len(self.coordinate_indices) != self._params.rest_configuration.size:
            raise ValueError("One rest coordinate is required per selected index.")

    @property
    def params(self):
        return self._params

    def with_params(self, params):
        if not isinstance(params, CoordinateImpedanceParams):
            raise TypeError("params must be CoordinateImpedanceParams.")
        return CoordinateImpedance(
            coordinate_indices=self.coordinate_indices,
            stiffness=params.stiffness,
            damping=params.damping,
            rest_configuration=params.rest_configuration,
        )

    def validate_structure_for_robot(self, robot):
        if any(i >= robot.num_internal_dofs for i in self.coordinate_indices):
            raise ValueError(
                "coordinate_indices exceed the robot's internal coordinates."
            )

    def _selection(self, robot, q):
        _, internal = robot.split_configuration(q)
        indices = jnp.asarray(self.coordinate_indices, dtype=jnp.int32)
        return internal[
            indices
        ] - self.params.rest_configuration, indices + robot.num_base_velocities

    def elastic_force(self, robot, q):
        displacement, indices = self._selection(robot, q)
        return (
            jnp.zeros(robot.num_velocities, dtype=q.dtype)
            .at[indices]
            .set(self.params.stiffness @ displacement)
        )

    def elastic_energy(self, robot, q):
        displacement, _ = self._selection(robot, q)
        return 0.5 * displacement @ self.params.stiffness @ displacement

    def damping_matrix(self, robot, q):
        _, indices = self._selection(robot, q)
        return (
            jnp.zeros((robot.num_velocities, robot.num_velocities), dtype=q.dtype)
            .at[indices[:, None], indices[None, :]]
            .set(self.params.damping)
        )
