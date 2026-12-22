"""Explicit spring/damper matrices on selected internal robot coordinates."""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array

from soromox.execution.jax.parameters import BaseSystemParams, _as_eager_numpy

from .core import PassiveElement


class CoordinateImpedanceParams(BaseSystemParams):
    stiffness: Array
    damping: Array
    rest_configuration: Array

    def __check_init__(self):
        """Normalize parameter leaves and validate the resulting component.

        Returns:
            None. Normalizes numeric leaves and validates the resulting parameters.
        """
        for name in ("stiffness", "damping", "rest_configuration"):
            object.__setattr__(self, name, jnp.asarray(getattr(self, name)))
        self.validate_for_update()

    def _normalize_replacement(self, name, value):
        """Normalize a replacement parameter leaf.

        Args:
            name: Parameter field name.
            value: Replacement value to normalize before validation.

        Returns:
            Normalized replacement value suitable for the parameter PyTree.
        """
        return jnp.asarray(value)

    def validate_structure(self):
        """Validate static shapes and coordinate-layout constraints.

        Returns:
            None. Raises an exception if parameter shapes or static choices are invalid.
        """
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
        """Validate physical values on eager arrays.

        Returns:
            None. Raises an exception if eager physical values violate their domains.
        """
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
    The resisting effort is ``K @ (q_selected - q_rest) + D @ v_selected``.
    This optional component adds its force and energy to the robot's intrinsic
    response; it does not replace existing material or generalized matrices.
    It supports additional coordinate springs, including nonzero rest states
    and coupling across segments. Fixed-basis links configured with generalized
    matrices can update those matrices directly without this component.
    Physical rod elasticity belongs in ``LinkSpec.material``. Routed passive
    tendons use ``ThreadlikeImpedance``, whose extension is a path-length change.

    Attributes:
        coordinate_indices: Internal-coordinate selection in matrix row order.
    """

    _params: CoordinateImpedanceParams
    coordinate_indices: tuple[int, ...] = eqx.field(static=True)

    def __init__(self, *, coordinate_indices, stiffness, damping, rest_configuration):
        """Construct the component from its physical and structural inputs.

        Args:
            coordinate_indices: Unique internal-coordinate indices; floating-base
                coordinates are excluded.
            stiffness: Symmetric positive-semidefinite coordinate stiffness matrix.
            damping: Symmetric positive-semidefinite coordinate damping matrix.
            rest_configuration: Rest values of the selected internal coordinates.

        Returns:
            None. Initializes the instance and validates its static layout.
        """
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
        """Return the canonical parameters of this component.

        Returns:
            Canonical parameter PyTree owned by this component.
        """
        return self._params

    def with_params(self, params):
        """Create a component copy with replacement parameters.

        Args:
            params: Typed physical parameters with the existing coordinate and segment
                layout.

        Returns:
            A new component with replaced parameters and unchanged coordinate selection.
        """
        if not isinstance(params, CoordinateImpedanceParams):
            raise TypeError("params must be CoordinateImpedanceParams.")
        return CoordinateImpedance(
            coordinate_indices=self.coordinate_indices,
            stiffness=params.stiffness,
            damping=params.damping,
            rest_configuration=params.rest_configuration,
        )

    def validate_structure_for_robot(self, robot):
        """Evaluate validate structure for robot.

        Args:
            robot: Robot supplying the coordinate layout and passive-element context.

        Returns:
            None. Raises ValueError if any selected coordinate is outside the robot.
        """
        if any(i >= robot.num_internal_dofs for i in self.coordinate_indices):
            raise ValueError(
                "coordinate_indices exceed the robot's internal coordinates."
            )

    def _selection(self, robot, q):
        """Selected displacements from rest and their indices in generalized-velocity
        order.

        Args:
            robot: Robot supplying the coordinate layout and passive-element context.
            q: Configuration coordinates in the ordering expected by this operation.

        Returns:
            Selected displacements from rest and their indices in generalized-velocity
            order.
        """
        _, internal = robot.split_configuration(q)
        indices = jnp.asarray(self.coordinate_indices, dtype=jnp.int32)
        return internal[
            indices
        ] - self.params.rest_configuration, indices + robot.num_base_velocities

    def elastic_force(self, robot, q):
        """Positive resisting elastic effort, shape ``(num_velocities,)``.

        Args:
            robot: Robot supplying the coordinate layout and passive-element context.
            q: Configuration coordinates in the ordering expected by this operation.

        Returns:
            Positive resisting elastic effort, shape ``(num_velocities,)``.
        """
        displacement, indices = self._selection(robot, q)
        return (
            jnp.zeros(robot.num_velocities, dtype=q.dtype)
            .at[indices]
            .set(self.params.stiffness @ displacement)
        )

    def elastic_energy(self, robot, q):
        """Scalar stored elastic energy.

        Args:
            robot: Robot supplying the coordinate layout and passive-element context.
            q: Configuration coordinates in the ordering expected by this operation.

        Returns:
            Scalar stored elastic energy.
        """
        displacement, _ = self._selection(robot, q)
        return 0.5 * displacement @ self.params.stiffness @ displacement

    def damping_matrix(self, robot, q):
        """Generalized damping matrix, shape ``(num_velocities, num_velocities)``.

        Args:
            robot: Robot supplying the coordinate layout and passive-element context.
            q: Configuration coordinates in the ordering expected by this operation.

        Returns:
            Generalized damping matrix, shape ``(num_velocities, num_velocities)``.
        """
        _, indices = self._selection(robot, q)
        return (
            jnp.zeros((robot.num_velocities, robot.num_velocities), dtype=q.dtype)
            .at[indices[:, None], indices[None, :]]
            .set(self.params.damping)
        )
