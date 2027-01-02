"""Model-based feedback with explicit references and controller memory."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Any, NamedTuple

from .. import model as sm
from ..execution.arrays import Control, Parameters, State
from ..execution.queries import ErrorPolicy, UnsupportedQueryError
from ..execution.status import Status
from .closed_loop import ClosedLoop

if TYPE_CHECKING:
    from ..execution.runtime import ModelRuntime


class Gains(NamedTuple):
    """Diagonal proportional and derivative gains, with worlds first."""

    kp: Any
    kd: Any


class Reference(NamedTuple):
    """Desired position, velocity and acceleration in the controller space."""

    q: Any
    v: Any
    a: Any


class ControllerState(NamedTuple):
    """Stateless feedback has no dynamic memory distinct from the plant."""


@dataclass(frozen=True, kw_only=True)
class ImpedanceTracker:
    """Apply proportional and derivative feedback in generalized force units.

    Args:
        model: Nominal model in the controller's coordinates.
        joints: Optional assertion of the joint order for a fully joint driven model.
        allocation: Square solve or a callable mapping (actuation_matrix, force)
            to efforts. Supply a callable for redundant or underactuated plants.
    """

    model: sm.Model
    joints: Sequence[sm.JointSpec | sm.Joint] | None = None
    allocation: str | Callable = "solve"

    def __post_init__(self) -> None:
        """Check the static control contract before binding."""
        if not isinstance(self.model, sm.Model):
            raise TypeError("Expected a built model")
        if self.allocation != "solve" and not callable(self.allocation):
            raise ValueError("Choose 'solve' or supply a callable allocation")
        if self.joints is not None:
            joints = tuple(self.joints)
            columns = [
                i
                for joint in joints
                for i in range(
                    *self.model[joint].layout.v.indices(
                        self.model.num_generalized_velocities
                    )
                )
            ]
            if columns != list(range(self.model.num_generalized_velocities)):
                raise ValueError("List all joints in velocity order or omit joints")
            object.__setattr__(self, "joints", joints)


class ComputedTorqueTracker(ImpedanceTracker):
    """Apply inverse dynamics to reference acceleration plus PD feedback."""


class FeedforwardCompensationTracker(ImpedanceTracker):
    """Add inverse dynamics at the reference to generalized PD effort."""


class MixedStateFeedbackTracker(ImpedanceTracker):
    """Use measured inertia, Coriolis and damping matrices with desired motion."""


class GravityCancellationRegulator(ImpedanceTracker):
    """Add measured gravity compensation to generalized PD effort."""


@dataclass(frozen=True, kw_only=True)
class OperationalSpaceImpedanceTracker(ImpedanceTracker):
    """Project a translational spring and damper through the world Jacobian.

    Args:
        model: Nominal mechanism.
        joints: Optional assertion of joint order.
        allocation: Effort allocation policy.
        target: One material point or joint frame of the nominal mechanism.
    """

    target: sm.Frame


class ActuationSpaceImpedanceTracker(ImpedanceTracker):
    """Compare signed transmission coordinates and rates directly in effort order."""


class Controller:
    """Bind a feedback law to a plant, a nominal model and native array operations."""

    def __init__(
        self,
        runtime: ModelRuntime,
        tracker: ImpedanceTracker,
        *,
        state_map: Callable | None = None,
        command_map: Callable | None = None,
    ) -> None:
        """Resolve the queries and allocation required by a law.

        Args:
            runtime: Plant runtime.
            tracker: Feedback law and nominal model.
            state_map: Map (nominal runtime, plant parameters, measurement) to a nominal state.
            command_map: Map (plant runtime, plant parameters, measurement, efforts) to Control.

        Raises:
            ValueError: If projection or allocation is ambiguous.
            UnsupportedQueryError: If no command inverse or required query is available.
        """
        if not isinstance(tracker, ImpedanceTracker):
            raise TypeError("Expected a feedback tracker")
        if len(runtime.groups) != 1:
            raise UnsupportedQueryError("Bind a controller to one model layout")
        self.runtime = runtime
        self.tracker = tracker
        self.state_map = state_map
        self.command_map = command_map
        model = tracker.model
        self.nominal = runtime
        if model is not runtime.models[0]:
            if state_map is None or command_map is None:
                raise ValueError(
                    "A reduced nominal model requires state_map and command_map"
                )
            self.nominal = model.prepare(
                backend=runtime.backend,
                device=runtime._device_selector,
                dtype=runtime.dtype,
                num_worlds=runtime.num_worlds,
                forward_dynamics_solver=runtime.forward_dynamics_solver,
            )
        if command_map is None:
            for drive in model.spec.actuators:
                if (
                    not isinstance(drive.model, sm.DirectEffort)
                    or drive.command_filter is not None
                    or drive.command_ranges
                    or drive.effort_ranges
                    or any(
                        isinstance(t, sm.ThreadlikeTransmission)
                        for t in drive.transmissions
                    )
                ):
                    raise UnsupportedQueryError(
                        "Filtered, limited or unilateral drives require an explicit command_map"
                    )
        self.width = model.num_generalized_velocities
        self.position_width = model.num_generalized_coordinates
        needs = []
        if isinstance(tracker, ActuationSpaceImpedanceTracker):
            self.width = self.position_width = model.num_efforts
            needs.extend(("transmission_coordinates", "transmission_rates"))
        else:
            if tracker.allocation == "solve" and (
                not self.width or self.width != model.num_efforts
            ):
                raise ValueError(
                    "A nonsquare actuation matrix requires explicit allocation"
                )
            needs.append("actuation_matrix")
            if isinstance(tracker, OperationalSpaceImpedanceTracker):
                tracker.target._validate_attachment()
                self.width = self.position_width = 3
                needs.extend(("forward_kinematics", "jacobian"))
            elif isinstance(
                tracker, (ComputedTorqueTracker, FeedforwardCompensationTracker)
            ):
                needs.append("inverse_dynamics")
            elif isinstance(tracker, GravityCancellationRegulator):
                needs.append("gravity_force")
            elif isinstance(tracker, MixedStateFeedbackTracker):
                needs.extend(
                    (
                        "inertia_matrix",
                        "coriolis_matrix",
                        "gravity_force",
                        "elastic_force",
                        "damping_matrix",
                    )
                )
        for name in needs:
            self.nominal.query(name)

    def _field(self, value: Any, width: int, name: str) -> Any:
        """Validate a reference or gain without transferring device data.

        Args:
            value: Native array.
            width: Required trailing dimension.
            name: Field name for diagnostics.

        Returns:
            Values in world order.
        """
        self.runtime._ops.validate(self.runtime, value, name)
        if value.shape not in ((1, width), (self.runtime.num_worlds, width)):
            raise ValueError(f"{name} requires (1 or W, {width})")
        return self.runtime._ops.broadcast(value, self.runtime.num_worlds)

    def parameters(self, *, kp: Any, kd: Any) -> Gains:
        """Build gains with one row or a row for each world.

        Args:
            kp: Proportional gain per velocity component.
            kd: Derivative gain per velocity component.

        Returns:
            Native gain arrays.
        """
        return Gains(
            self._field(kp, self.width, "kp"), self._field(kd, self.width, "kd")
        )

    def reference(self, *, q: Any, v: Any, a: Any = None) -> Reference:
        """Bind a target in configuration, task or transmission coordinates.

        Args:
            q: Desired position.
            v: Desired velocity.
            a: Desired acceleration, zero by default.

        Returns:
            Native reference rows.
        """
        v = self._field(v, self.width, "v")
        return Reference(
            self._field(q, self.position_width, "q"),
            v,
            self.runtime._ops.feedback.zeros(v)
            if a is None
            else self._field(a, self.width, "a"),
        )

    def state(self) -> ControllerState:
        """Initialize feedback memory.

        Returns:
            Empty memory for algebraic feedback.
        """
        return ControllerState()

    allocate_state = state

    def state_derivative(
        self,
        params: Parameters,
        gains: Gains,
        state: State,
        memory: ControllerState,
        reference: Reference,
    ) -> ControllerState:
        """Return continuous controller rates.

        Args:
            params: Physical parameters.
            gains: Controller gains.
            state: Measured state.
            memory: Controller memory.
            reference: Desired motion.

        Returns:
            Empty rates for these stateless laws.
        """
        return ControllerState()

    def evaluate(
        self,
        params: Parameters,
        gains: Gains,
        state: State,
        memory: ControllerState,
        reference: Reference,
        *,
        nominal_params: Parameters | None = None,
        external_force: Any = None,
    ) -> tuple[Control, Status]:
        """Compute commands without advancing any clocks.

        Args:
            params: Plant parameters.
            gains: Proportional and derivative gains.
            state: Plant measurement.
            memory: Current controller memory.
            reference: Desired motion in the tracking space.
            nominal_params: Independent model parameters, required for a reduced model.
            external_force: Known generalized force in nominal coordinates.

        Returns:
            Commands and per-world diagnostics.
        """
        plant, run, law = self.runtime, self.nominal, self.tracker
        plant._check_live()
        if (
            params.runtime is not plant
            or state.runtime is not plant
            or not isinstance(memory, ControllerState)
        ):
            raise ValueError("Controller inputs must belong to the bound plant")
        p = params if nominal_params is None else nominal_params
        if p.runtime is not run:
            raise ValueError("Supply nominal_params from controller.nominal")
        x = self.state_map(run, params, state) if self.state_map is not None else state
        if x.runtime is not run:
            raise ValueError("state_map must return a nominal state")
        for name, value, width in (
            ("kp", gains.kp, self.width),
            ("kd", gains.kd, self.width),
            ("q", reference.q, self.position_width),
            ("v", reference.v, self.width),
            ("a", reference.a, self.width),
        ):
            run._ops.validate(run, value, name)
            if value.shape != (run.num_worlds, width):
                raise ValueError(f"Invalid controller {name} shape")
        ops = run._ops.feedback
        status = run.status()

        def query(name: str, *args: Any, at: State = x) -> Any:
            """Accumulate query failures without synchronizing the device.

            Args:
                name: Resolved mechanical operation.
                *args: Query-specific inputs.
                at: Evaluation state.

            Returns:
                Numerical result in world order.
            """
            nonlocal status
            value, check = run.query(name)(p, at, *args, errors="return")
            status = run._ops.merge_status(status, check)
            return value

        direct = isinstance(law, ActuationSpaceImpedanceTracker)
        if direct:
            error = ops.add(reference.q, query("transmission_coordinates"), -1.0)
            velocity = query("transmission_rates")
        elif isinstance(law, OperationalSpaceImpedanceTracker):
            pose = query("forward_kinematics", law.target)
            jacobian = query("jacobian", law.target)
            error = ops.add(reference.q, ops.translation(pose), -1.0)
            velocity = ops.product(jacobian, x.v, linear=True)
        else:
            error = run.configuration_difference(x.q, reference.q)
            velocity = x.v
        force = ops.pd(gains.kp, gains.kd, error, reference.v, velocity)
        if isinstance(law, ComputedTorqueTracker):
            force = query("inverse_dynamics", ops.add(reference.a, force))
        elif isinstance(law, GravityCancellationRegulator):
            force = ops.add(force, query("gravity_force"))
        elif isinstance(law, OperationalSpaceImpedanceTracker):
            force = ops.product(jacobian, force, linear=True, transpose=True)
        elif isinstance(
            law, (FeedforwardCompensationTracker, MixedStateFeedbackTracker)
        ):
            target = x.at.set(q=reference.q, v=reference.v)
            if isinstance(law, FeedforwardCompensationTracker):
                force = ops.add(
                    force, query("inverse_dynamics", reference.a, at=target)
                )
            else:
                for name, direction in (
                    ("inertia_matrix", reference.a),
                    ("coriolis_matrix", reference.v),
                    ("damping_matrix", reference.v),
                ):
                    force = ops.add(force, ops.product(query(name), direction))
                force = ops.add(force, query("gravity_force"))
                force = ops.add(force, query("elastic_force", at=target))
        if direct:
            if external_force is not None:
                raise ValueError("Transmission feedback accepts no generalized force")
            efforts = force
        else:
            if external_force is not None:
                force = ops.add(
                    force,
                    self._field(
                        external_force,
                        law.model.num_generalized_velocities,
                        "external_force",
                    ),
                    -1.0,
                )
            matrix = query("actuation_matrix")
            if callable(law.allocation):
                efforts = self._field(
                    law.allocation(matrix, force), law.model.num_efforts, "allocation"
                )
            else:
                efforts, check = ops.solve(run, matrix, force)
                status = run._ops.merge_status(status, check)
        if self.command_map is not None:
            command = self.command_map(plant, params, state, efforts)
            if not isinstance(command, Control) or command.runtime is not plant:
                raise ValueError("command_map must return plant commands")
        else:
            leaves = {}
            for drive in law.model.spec.actuators:
                fields = law.model[drive].u
                leaves[law.model, drive, "u"] = (
                    efforts
                    if drive.num_efforts == law.model.num_efforts
                    else plant._ops.extract(
                        efforts, fields.start, (drive.num_control_inputs,)
                    )
                )
            command = Control(plant, leaves)
        return command, status

    def step(
        self,
        params: Parameters,
        gains: Gains,
        state: State,
        memory: ControllerState,
        reference: Reference,
        *,
        dt: float,
        nominal_params: Parameters | None = None,
        external_force: Any = None,
        errors: ErrorPolicy = "raise",
    ) -> Any:
        """Sample a command at the current measurement.

        Args:
            params: Plant parameters.
            gains: Controller gains.
            state: Current measurement.
            memory: Previous controller state.
            reference: Desired motion.
            dt: Period in seconds.
            nominal_params: Optional independent nominal parameters.
            external_force: Known external effort.
            errors: Raise or return diagnostics.

        Returns:
            Command and next memory, optionally paired with diagnostics.
        """
        if not isfinite(dt) or dt <= 0 or errors not in ("raise", "return"):
            raise ValueError("Invalid controller period or error policy")
        u, status = self.evaluate(
            params,
            gains,
            state,
            memory,
            reference,
            nominal_params=nominal_params,
            external_force=external_force,
        )
        if errors == "return":
            return (u, memory), status
        status.raise_if_failed()
        return u, memory

    def bind(self, integrator: Any, control_dt: float | None) -> ClosedLoop:
        """Compose a controller with a plant integrator.

        Args:
            integrator: Bound plant method.
            control_dt: Hold period, or None for feedback at each stage.

        Returns:
            Closed loop owner.
        """
        return ClosedLoop(integrator, self, control_dt)
