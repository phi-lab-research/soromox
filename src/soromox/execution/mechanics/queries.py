"""Resolve mechanical capabilities, inputs and result shapes before evaluation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import fields as dataclass_fields
from typing import TYPE_CHECKING, Any

from ...model import CoordinateImpedance, Frame, Model
from ..arrays import Control, Parameters, State
from ..queries import ErrorPolicy, Query, UnsupportedQueryError
from ..status import Status
from .types import DynamicsTerms

if TYPE_CHECKING:
    from ..constraints import InitialConstraintResponse
    from ..integration.fixed import FixedStepIntegrator
    from ..runtime import ModelRuntime
    from ..warp.mechanics.workspace import Workspace
    from ..warp.scheduling.binding import BoundOperation

TERM_NAMES = tuple(field.name for field in dataclass_fields(DynamicsTerms))
KINEMATICS = ("forward_kinematics", "jacobian", "strain")
DERIVED_MATRICES = ("stiffness_matrix", "damping_matrix", "coriolis_matrix")
SYSTEM_MATRICES = ("inertia_matrix", *DERIVED_MATRICES)
FORCE_COMPONENTS = ("elastic_force", "damping_force")
# Explicit components distinguish a physical energy from a similarly named query.
ENERGY_COMPONENTS = {
    "kinetic_energy": ("kinetic",),
    "gravitational_energy": ("gravitational",),
    "elastic_energy": ("elastic",),
    "potential_energy": ("gravitational", "elastic"),
    "total_energy": ("kinetic", "gravitational", "elastic"),
}
ENERGIES = tuple(ENERGY_COMPONENTS)
TERM_QUERIES = (
    *TERM_NAMES,
    *DERIVED_MATRICES,
    *FORCE_COMPONENTS,
    *ENERGIES,
    "dynamics_terms",
)
EFFORT_QUERIES = ("inverse_dynamics", "inertia_product")
OPERATIONS = (
    *KINEMATICS,
    *TERM_QUERIES,
    "static_residual",
    "inverse_dynamics",
    "forward_dynamics",
    "inertia_product",
)


def unsupported(model: Model, name: str) -> str | None:
    """Check joint and material support for an open tree.

    Args:
        model: Resolved layout.
        name: Requested operation.

    Returns:
        Missing requirement or None for a supported binding.
    """
    if name == "cross_section_contours":
        name = "forward_kinematics"
    if name not in OPERATIONS:
        return "unknown mechanical operation"
    spec = model.spec
    for joint in spec.joints:
        if joint.kind not in (
            "fixed",
            "revolute",
            "prismatic",
            "screw",
            "compound",
            "planar",
            "free",
        ):
            return f"unsupported joint kind {joint.kind}"
    if name not in KINEMATICS and any(
        not isinstance(element, CoordinateImpedance)
        for element in spec.passive_elements
    ):
        return "unsupported passive element"
    return None


def output_shape(
    name: str, num_worlds: int, num_dofs: int, sample_shape: tuple[int, ...] = ()
) -> tuple[int, ...] | DynamicsTerms[tuple[int, ...]]:
    """Describe one homogeneous result in world order.

    Args:
        name: Resolved operation.
        num_worlds: Number of worlds in the group.
        num_dofs: Number of generalized velocities.
        sample_shape: Optional sample axes after the world axis of a frame coordinate.

    Returns:
        Array dimensions or the four named dimensions for a combined query.

    Raises:
        UnsupportedQueryError: If the operation has no mechanical result layout.
    """
    if name not in OPERATIONS:
        raise UnsupportedQueryError(f"Unknown mechanical query: {name}")
    if name == "forward_kinematics":
        return (num_worlds, *sample_shape, 4, 4)
    if name == "jacobian":
        return (num_worlds, *sample_shape, 6, num_dofs)
    if name == "strain":
        return (num_worlds, *sample_shape, 6)
    if name in ENERGIES:
        return (num_worlds,)
    vector = (num_worlds, num_dofs)
    matrix = (num_worlds, num_dofs, num_dofs)
    if name == "dynamics_terms":
        return DynamicsTerms(matrix, vector, vector, vector)
    return matrix if name in SYSTEM_MATRICES else vector


def _validate_operands(
    runtime: ModelRuntime, params: Parameters, state: State, errors: ErrorPolicy
) -> None:
    """Check inputs shared by mechanical queries before launching a backend.

    Args:
        runtime: Owner of the query.
        params: Physical parameters.
        state: Mechanical and actuator state.
        errors: Host or device error handling.

    Returns:
        None. Validate ownership and native arrays in place.

    Raises:
        TypeError: If the operands have the wrong type.
        ValueError: If ownership, device, precision or error policy is invalid.
    """
    runtime._check_live()
    if errors not in ("raise", "return"):
        raise ValueError("Choose errors='raise' or errors='return'")
    if not isinstance(params, Parameters) or not isinstance(state, State):
        raise TypeError("Expected Parameters and State")
    for data in (params, state):
        if data.runtime is not runtime:
            raise ValueError("Operands must belong to this runtime")
        for (_, _, key), leaf in data._leaves.items():
            data._validate_leaf(leaf, key)


def _validate_vector(runtime: ModelRuntime, field: str, value: Any) -> None:
    """Validate an external force or acceleration before any numerical work.

    Args:
        runtime: Owner of the world groups.
        field: Public operand name used in diagnostics.
        value: One native array or one array per model.

    Returns:
        None. Validate all groups before dispatch.

    Raises:
        TypeError: If the native array or precision is incompatible.
        ValueError: If the model keys, device or dimensions are incompatible.
    """
    grouped = isinstance(value, dict)
    if grouped and (len(runtime.groups) == 1 or value.keys() != runtime.groups.keys()):
        raise ValueError(f"Supply {field} for each distinct model")
    for model, world_ids in runtime.groups.items():
        array = value[model] if grouped else value
        runtime._ops.validate(runtime, array, field)
        num_worlds = len(world_ids) if grouped else runtime.num_worlds
        num_dofs = model.num_generalized_velocities
        if array.shape not in ((1, num_dofs), (num_worlds, num_dofs)):
            raise ValueError(
                f"Expected {field} with one or {num_worlds} rows and {num_dofs} columns"
            )


class _MechanicalQuery(Query):
    """Validate shared operands and handle per-world diagnostics."""

    def _execute(
        self,
        params: Parameters,
        state: State,
        *,
        target: Frame | dict[Model, Frame] | None = None,
        generalized_input: Any = None,
        implicit_integrator: FixedStepIntegrator | None = None,
        errors: ErrorPolicy,
        workspace: Workspace | None,
        out: Any,
        status: Status | None,
        initial_response: InitialConstraintResponse | None = None,
    ) -> Any:
        """Dispatch normalized operands to the selected backend.

        Args:
            params: Physical parameters.
            state: Current mechanical state.
            target: Frame or per-model frames for a kinematic query.
            generalized_input: Validated force or prescribed acceleration.
            implicit_integrator: Bound method for implicit passive forces, otherwise None.
            errors: Raise on the host or return diagnostics.
            workspace: Optional Warp scratch buffers.
            out: Optional Warp result buffers.
            status: Optional Warp diagnostics.
            initial_response: Optional physical response for the first stage of a step.

        Returns:
            Query value and, in return mode, the device status.

        Raises:
            TypeError: If the primary operands have the wrong type.
            ValueError: If an operand belongs to another runtime or the error policy is invalid.
            UnsupportedQueryError: If the backend cannot accept caller storage.
        """
        _validate_operands(self.runtime, params, state, errors)
        evaluate = self.evaluate
        if self.name == "forward_dynamics" and self.runtime.has_constraints:
            evaluate = self.runtime._constrained_acceleration
        value, diagnostics = evaluate(
            params,
            state,
            target=target,
            generalized_input=generalized_input,
            implicit_integrator=implicit_integrator,
            workspace=workspace,
            out=out,
            status=status,
            **(
                {"initial_response": initial_response}
                if initial_response is not None
                else {}
            ),
        )
        if errors == "return":
            return value, diagnostics
        diagnostics.raise_if_failed()
        return value


class _FrameQuery(_MechanicalQuery):
    """Evaluate the world pose or material strain at the requested frame."""

    def __call__(
        self,
        params: Parameters,
        state: State,
        target: Frame | dict[Model, Frame],
        *,
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Evaluate the world pose or material strain at the requested frame.

        Args:
            params: Physical parameters of the bound runtime.
            state: Current configuration and velocities.
            target: Frame or per-model frames, including optional sample axes.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Native results in world order, grouped by model for mixed layouts,
            optionally paired with diagnostics.
        """
        if target is None:
            raise TypeError("Supply a target Frame")
        return self._execute(
            params,
            state,
            target=target,
            errors=errors,
            workspace=workspace,
            out=out,
            status=status,
        )


class _JacobianQuery(_MechanicalQuery):
    """Evaluate a Jacobian at the requested frame."""

    def __call__(
        self,
        params: Parameters,
        state: State,
        target: Frame | dict[Model, Frame],
        *,
        expressed_in: str = "world",
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Evaluate a Jacobian at the requested frame.

        Args:
            params: Physical parameters of the bound runtime.
            state: Current configuration and velocities.
            target: Frame or per-model frames, including optional sample axes.
            expressed_in: World or local axes.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Native results in world order, grouped by model for mixed layouts,
            optionally paired with diagnostics.
        """
        if target is None:
            raise TypeError("Supply a target Frame")
        if expressed_in not in ("world", "local"):
            raise ValueError("Choose world or local axes")
        result = self._execute(
            params,
            state,
            target=target,
            errors=errors,
            workspace=workspace,
            out=out,
            status=status,
        )

        if expressed_in == "world":
            return result
        pose, _ = self.runtime.forward_kinematics(
            params, state, target, errors="return"
        )
        jacobian, diagnostics = result if errors == "return" else (result, None)
        to_local = self.runtime._ops.rotate_jacobian_to_local
        value = (
            {model: to_local(pose[model], group) for model, group in jacobian.items()}
            if isinstance(jacobian, dict)
            else to_local(pose, jacobian)
        )
        return (value, diagnostics) if errors == "return" else value


@dataclass(frozen=True)
class _TermsQuery(_MechanicalQuery):
    """Evaluate a matrix, force, energy or the four terms of the dynamics equation."""

    try_replay_terms: Callable | None = None
    """Try a previously validated binding before walking the operands."""

    def bind(
        self,
        params: Parameters,
        state: State,
        *,
        out: Any,
        status: Status,
        errors: ErrorPolicy = "return",
        workspace: Workspace | None = None,
    ) -> BoundOperation:
        """Prepare a Warp query for repeated launches or CUDA graph capture.

        Args:
            params: Parameters on this runtime.
            state: Current configuration and velocity storage.
            out: Independent destination arrays.
            status: Device diagnostics. Clear explicitly between independent runs.
            errors: Bound operations require device diagnostics ("return").
            workspace: Optional query scratch.

        Returns:
            A fixed operation. Edit values in place and rebind after replacing storage.
        """
        if self.runtime.backend != "warp":
            raise UnsupportedQueryError("Mechanical command binding requires Warp")
        if errors != "return" or out is None or status is None:
            raise ValueError("Supply out, status and errors='return' for binding")
        return self.runtime._ops.bind_terms(self, params, state, out, status, workspace)

    def __call__(
        self,
        params: Parameters,
        state: State,
        *,
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Evaluate a matrix, force, energy or the four terms of the dynamics equation.

        Args:
            params: Physical parameters of the bound runtime.
            state: Current configuration and velocities.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Native results in world order, grouped by model for mixed layouts,
            optionally paired with diagnostics.
        """

        if (
            self.try_replay_terms is not None
            and errors in ("raise", "return")
            and self.try_replay_terms(params, state, workspace, out, status)
        ):
            if errors == "return":
                return out, status
            status.raise_if_failed()
            return out
        return self._execute(
            params, state, errors=errors, workspace=workspace, out=out, status=status
        )


class _GeneralizedEffortQuery(_MechanicalQuery):
    """Compute inertial or total generalized effort for a prescribed acceleration."""

    def __call__(
        self,
        params: Parameters,
        state: State,
        acceleration: Any,
        *,
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Compute inertial or total generalized effort for a prescribed acceleration.

        Args:
            params: Physical parameters of the bound runtime.
            state: Current configuration and velocities.
            acceleration: Native acceleration array of shape ``(1, nv)`` or ``(W, nv)``, or a dictionary by model.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Native results in world order, grouped by model for mixed layouts,
            optionally paired with diagnostics.
        """
        if acceleration is None:
            raise TypeError(f"{self.name} requires acceleration")
        _validate_vector(self.runtime, "acceleration", acceleration)
        return self._execute(
            params,
            state,
            generalized_input=acceleration,
            errors=errors,
            workspace=workspace,
            out=out,
            status=status,
        )


class _ForwardDynamicsQuery(_MechanicalQuery):
    """Solve for generalized acceleration."""

    def __call__(
        self,
        params: Parameters,
        state: State,
        control: Control | None = None,
        *,
        external_force: Any = None,
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Solve for generalized acceleration.

        Args:
            params: Physical parameters of the bound runtime.
            state: Current configuration and velocities.
            control: Commands applied through the configured actuator models.
            external_force: Applied generalized effort conjugate to velocity, with shape
                ``(1, nv)`` or ``(W, nv)``, or a dictionary by model. Defaults to zero.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Native results in world order, grouped by model for mixed layouts,
            optionally paired with diagnostics.
        """
        external_force = self._generalized_force(params, state, control, external_force)
        return self._execute(
            params,
            state,
            generalized_input=external_force,
            errors=errors,
            workspace=workspace,
            out=out,
            status=status,
        )

    def _generalized_force(
        self,
        params: Parameters,
        state: State,
        control: Control | None,
        external_force: Any,
    ) -> Any:
        """Combine actuator and caller forces once before solving.

        Args:
            params: Physical fields.
            state: Current state.
            control: Optional commands.
            external_force: Additional generalized force.

        Returns:
            Total applied load or None.
        """
        if control is not None:
            if not isinstance(control, Control):
                raise TypeError("Expected Control")
            if control.runtime is not self.runtime:
                raise ValueError("Operands must belong to this runtime")
        if any(model.num_control_inputs for model in self.runtime.groups):
            groups, _ = self.runtime._ops.project(
                self.runtime, params, state, control, external_force
            )
            external_force = {
                model: terms.generalized_force for model, terms in groups.items()
            }
            if len(groups) == 1:
                external_force = next(iter(external_force.values()))
        if external_force is not None:
            _validate_vector(self.runtime, "external_force", external_force)
        return external_force


def bind(
    runtime: ModelRuntime,
    name: str,
    evaluate: Callable,
    *,
    try_replay_terms: Callable | None = None,
) -> Query:
    """Bind the public signature for a validated mechanical operation.

    Args:
        runtime: Owner of the query.
        name: Supported operation name.
        evaluate: Native evaluator consuming normalized inputs.
        try_replay_terms: Submit cached dynamics terms commands when the binding still matches.

    Returns:
        A callable with only the primary operands of the selected family.

    Raises:
        UnsupportedQueryError: If no query family binds the requested operation.
    """
    if name in ("forward_kinematics", "strain"):
        return _FrameQuery(runtime, name, evaluate)
    if name == "jacobian":
        return _JacobianQuery(runtime, name, evaluate)
    if name in TERM_QUERIES or name == "static_residual":
        return _TermsQuery(runtime, name, evaluate, try_replay_terms)
    if name in EFFORT_QUERIES:
        return _GeneralizedEffortQuery(runtime, name, evaluate)
    if name == "forward_dynamics":
        return _ForwardDynamicsQuery(runtime, name, evaluate)
    raise UnsupportedQueryError(f"Unknown mechanical query: {name}")
