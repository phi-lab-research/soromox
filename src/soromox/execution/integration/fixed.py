"""Fixed steps, recording schedules and accepted endpoints."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from math import isclose, isfinite
from threading import local
from typing import TYPE_CHECKING, Any

from ..actuation import queries as actuation
from ..arrays import Control, Parameters, State
from ..constraints import InitialConstraintResponse, is_unilateral
from ..derivatives import DifferentiableQuery
from ..mechanics.coordinate_impedance import (
    CoordinateImpedanceDecomposition,
    decompose_coordinate_impedance,
)
from ..mechanics.layout import impedance_block_schedule
from ..queries import ErrorPolicy, UnsupportedQueryError
from ..status import Status
from .projection import ConstrainedIntegrator
from .protocols import StepOperator

if TYPE_CHECKING:
    from ...model import Model, ParameterRef
    from ..runtime import ModelRuntime
    from ..warp.scheduling.cuda.graph import CudaGraph


def ticks(value, dt, *, allow_zero=False):
    """Convert an elapsed time to an exact number of integration steps.

    Args:
        value: Requested seconds.
        dt: Fixed step in seconds.
        allow_zero: Permit the initial sample.

    Returns:
        Number of steps.
    """
    if not isfinite(value) or value < 0 or (not allow_zero and value == 0):
        raise ValueError("Expected a positive finite duration or period")
    count = round(value / dt)
    if not isclose(value, count * dt, rel_tol=1e-12) or (not allow_zero and count == 0):
        raise ValueError(
            f"{value} must align with dt={dt}, nearest multiple is {count * dt}"
        )
    return count


def schedule(dt, duration, save_dt, save_at):
    """Separate requested samples from the final accepted endpoint.

    Args:
        dt: Integration step.
        duration: Elapsed time.
        save_dt: Optional uniform output period.
        save_at: Optional explicit output offsets.

    Returns:
        Step count and selected endpoint indices.
    """
    n = ticks(duration, dt)
    if save_at is not None:
        if save_dt is not None:
            raise ValueError("Choose either save_dt or save_at")
        ids = tuple(ticks(t, dt, allow_zero=True) for t in save_at)
        if not ids or ids[-1] > n or any(a >= b for a, b in zip(ids, ids[1:])):
            raise ValueError("save_at must increase strictly within the duration")
    elif save_dt is not None:
        ids = (*range(0, n, ticks(save_dt, dt)), n)
    else:
        ids = (n,)
    return n, ids


@dataclass(frozen=True, eq=False)
class FixedStepIntegrator(ConstrainedIntegrator):
    """Run one fixed step operator on the runtime's world layout.

    Args:
        runtime: Prepared mechanism and backend.
        dt: Positive step duration in seconds.
        operator: Proposal and private storage requirements.
    """

    runtime: ModelRuntime
    dt: float
    operator: StepOperator
    _impedance_decompositions: dict[Model, CoordinateImpedanceDecomposition] = field(
        default_factory=dict, init=False, repr=False
    )
    _scratch: local = field(
        default_factory=local, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Validate the time grid and resolve coupled rates before tracing."""
        if not isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be positive and finite")
        self.runtime.query("state_derivative")
        if (
            self.uses_implicit_passive_forces
            and self.runtime.forward_dynamics_solver == "recursive"
        ):
            for model, worlds in self.runtime.groups.items():
                if not model._impedance_indices:
                    continue
                schedule = impedance_block_schedule(
                    model, len(worlds), self.runtime._frame_rows.get(model)
                )
                impedance_decomposition = decompose_coordinate_impedance(
                    model, self.dt, schedule=schedule
                )
                if impedance_decomposition is not None:
                    self._impedance_decompositions[model] = impedance_decomposition

    @property
    def uses_implicit_passive_forces(self) -> bool:
        """Check how the step evaluates elastic and damping forces.

        Returns:
            Whether to solve for the passive response over the bound interval.
        """
        return getattr(self.operator, "uses_implicit_passive_forces", False)

    def _impedance_decomposition(
        self, model: Model
    ) -> CoordinateImpedanceDecomposition | None:
        """Look up a model's implicit coupling.

        Args:
            model: Member of this integrator's world layout.

        Returns:
            Impedance decomposition for recursive elimination or None for a local or dense solve.
        """
        return self._impedance_decompositions.get(model)

    def _advance(
        self,
        params,
        state,
        control,
        previous=None,
        out=None,
        *,
        scratch=None,
        feedback: Callable | None = None,
        fused_step: Callable | None = None,
        projected: State | None = None,
        projected_inertia_cache: InitialConstraintResponse | None = None,
    ):
        """Evaluate one proposal and commit successful rows together.

        Args:
            params: Runtime physical fields.
            state: Last accepted state.
            control: Held commands.
            previous: Earlier failures to preserve.
            out: Optional Warp destination.
            scratch: Optional rollout storage for stage values and trial states.
            feedback: Stage command and diagnostic evaluator.
            fused_step: Backend implementation of the complete unconstrained step,
                including rate evaluation, validation and rollback.
            projected: Accepted entry state within a rollout. Keep state for rollback.
            projected_inertia_cache: Physical inertia at step entry, refreshed after endpoint projection.

        Returns:
            Accepted state and accumulated diagnostics.
        """
        ops = self.runtime._ops
        query = self.runtime.query("state_derivative")
        if (
            previous is None
            and feedback is None
            and out is None
            and scratch is None
            and len(self.runtime.groups) > 1
            and ops.groups.can_group(self.runtime)
        ):
            return ops.groups.execute(self.runtime, self, params, state, control)
        status = previous

        # A later stage can overwrite the factor workspace. Retain the
        # applied columns only, and never use implicit factors for constraint impulses.
        initial_response = projected_inertia_cache
        if self.runtime.has_constraints and len(self.runtime.groups) == 1:
            owners = self.runtime.constraint_owners[self.runtime.models[0]]
            if (
                is_unilateral(owners[-1])
                and self.runtime.models[0].num_generalized_velocities > 1
            ):
                initial_response = InitialConstraintResponse()

        def rates(current: State, index: int) -> tuple:
            """Evaluate a coupled derivative and accumulate failures.

            Args:
                current: Input or trial state.
                index: Private rate slot.

            Returns:
                Configuration, velocity and actuator rates.
            """
            nonlocal status
            if self.runtime.has_constraints and current is not initial_state:
                current, status = self.project_trial_state(params, current, status)
            stage = None if scratch is None else scratch.stages[index]
            command = control
            if feedback is not None:
                command, check = feedback(current)
                status = check if status is None else ops.merge_status(status, check)
            value, diagnostics = actuation.evaluate(
                query,
                params,
                current,
                command,
                None,
                "return",
                stage=stage,
                initial_response=initial_response if current is initial_state else None,
                implicit_integrator=self if self.uses_implicit_passive_forces else None,
            )
            if status is None:
                status = diagnostics
            elif diagnostics is not status:
                status = ops.merge_status(status, diagnostics)
            return value

        def trial(index: int) -> State | None:
            """Look up prepared storage.

            Args:
                index: Private trial slot.

            Returns:
                Reusable state or None for a functional update.
            """
            return None if scratch is None else scratch.trials[index]

        initial_state = state if projected is None else projected
        if self.runtime.has_constraints and projected is None:
            initial_state, status = self.project_trial_state(params, state, status)
        if fused_step is not None:
            return fused_step(
                initial_state, self.dt, rates=rates, status=status, out=out
            )
        proposal = self.operator.propose(
            initial_state, self.dt, rates=rates, updates=ops.integration, trial=trial
        )
        if self.runtime.has_constraints:
            proposal, status = self.project_trial_state(
                params,
                proposal,
                status,
                initial_state=initial_state,
                initial_response=initial_response,
                projected_inertia_cache=projected_inertia_cache,
            )
        return ops.integration.commit(state, proposal, status, out, scratch=scratch)

    def step(self, params, state, control=None, *, errors="raise", out=None):
        """Advance by the bound dt.

        Args:
            params: Physical parameters.
            state: Current plant and actuator state.
            control: Constant commands over the step.
            errors: Raise at the host or return device diagnostics.
            out: Independent Warp destination.

        Returns:
            Updated state and optionally status. Failed rows retain their inputs.
        """
        if errors not in ("raise", "return"):
            raise ValueError("Choose errors='raise' or errors='return'")
        result, status = self._advance(params, state, control, out=out)
        if errors == "return":
            return result, status
        status.raise_if_failed()
        return result

    def capture(
        self,
        params: Parameters,
        state: State,
        control: Control | None = None,
        *,
        steps: int,
        status: Status,
    ) -> CudaGraph:
        """Capture consecutive Warp CUDA steps with in-place continuation.

        Args:
            params: Bound physical inputs.
            state: Entry state and destination for every replay.
            control: Held input or zero commands.
            steps: Positive number of advances per replay.
            status: Diagnostics reset once per replay.

        Returns:
            A CUDA graph that advances the supplied state by steps times dt.
        """
        if self.runtime.backend != "warp" or not self.runtime.device.is_cuda:
            raise UnsupportedQueryError("Step capture requires Warp CUDA")
        if type(steps) is not int or steps < 1:
            raise ValueError("Expected a positive step count")
        return self.runtime._ops.capture_cuda_steps(
            self, params, state, control, steps, status
        )

    def rollout(
        self,
        params,
        state,
        control=None,
        *,
        duration,
        save_dt=None,
        save_at=None,
        errors="raise",
    ):
        """Advance with a constant command over a fixed duration.

        Args:
            params: Physical parameters.
            state: Initial plant state.
            control: Constant commands.
            duration: Elapsed seconds.
            save_dt: Regular recording period including both endpoints.
            save_at: Explicit offsets in seconds from the initial state.
            errors: Raise or return status.

        Returns:
            World first samples and the accepted endpoint, optionally with status.
        """
        return self._run(
            params, state, control, duration, save_dt, save_at, errors, None
        )

    def resume(
        self,
        continuation,
        params,
        control=None,
        *,
        duration,
        save_dt=None,
        save_at=None,
        errors="raise",
    ):
        """Continue from an accepted endpoint, independent of previous saves.

        Args:
            continuation: Checkpoint from this integrator.
            params: Same physical parameters.
            control: Same constant commands.
            duration: Additional elapsed seconds.
            save_dt: Regular recording period.
            save_at: Explicit offsets relative to the checkpoint.
            errors: Raise or return status.

        Returns:
            New samples and continuation, optionally with diagnostics.
        """
        if continuation.signature is not self:
            raise ValueError("Continuation belongs to another integrator")
        return self._run(
            params,
            continuation.state,
            control,
            duration,
            save_dt,
            save_at,
            errors,
            continuation.valid,
        )

    def _run(self, params, state, control, duration, save_dt, save_at, errors, valid):
        if errors not in ("raise", "return"):
            raise ValueError("Choose errors='raise' or errors='return'")
        self.runtime._check_live()
        count, ids = schedule(self.dt, duration, save_dt, save_at)
        result, status = self.runtime._ops.integration.rollout(
            self, params, state, control, count, ids, valid
        )
        if errors == "return":
            return result, status
        status.raise_if_failed()
        return result

    def query(
        self,
        name: str,
        *,
        derivative_mode: str = "mixed",
        modes: tuple[str, ...] = (),
        wrt: tuple[str | ParameterRef, ...] = (),
        coordinates: str = "storage",
    ) -> Callable | DifferentiableQuery:
        """Bind a step for evaluation or linearization.

        Args:
            name: The operation "step" for this bound method.
            derivative_mode: Use "mixed" to combine rules, "analytic" to require
                analytical coverage or "autodiff" for automatic differentiation.
            modes: Request "jvp", "vjp" or both. An empty tuple selects both
                when another derivative option is set.
            wrt: Operand names or parameter references. An empty
                tuple selects every differentiable input supplied at evaluation.
            coordinates: Use "storage" for the stored configuration or "tangent"
                for perturbations in generalized velocity coordinates.

        Returns:
            The primal callable with default options. Requesting products, inputs
            or a nondefault policy returns a differentiable query.

        Raises:
            ValueError: If the policy, product names or input selection are invalid.
            UnsupportedQueryError: If the operation, layout or rules are unsupported.
        """
        if name != "step":
            raise UnsupportedQueryError(name)
        if not (coordinates != "storage" or modes or wrt or derivative_mode != "mixed"):
            return StepQuery(self)
        return DifferentiableQuery(
            self.runtime,
            name,
            self.step,
            derivative_mode,
            tuple(modes or ("jvp", "vjp")),
            tuple(wrt),
            coordinates,
        )


@dataclass(frozen=True)
class StepQuery:
    """A callable fixed step with optional Warp command binding.

    Obtain this query with `solver.query("step")`.

    Attributes:
        integrator: Fixed step integrator that owns the method and step duration.
    """

    integrator: FixedStepIntegrator

    def __call__(
        self,
        params: Parameters,
        state: State,
        control: Control | None = None,
        *,
        errors: ErrorPolicy = "raise",
        out: State | None = None,
    ) -> Any:
        """Advance the coupled plant and actuator states.

        Args:
            params: Runtime parameters.
            state: Initial state.
            control: Held commands.
            errors: Host checks or returned diagnostics.
            out: Optional independent Warp state.

        Returns:
            Accepted state and optional diagnostics.
        """
        return self.integrator.step(params, state, control, errors=errors, out=out)

    def bind(
        self,
        params: Parameters,
        state: State,
        control: Control | None = None,
        *,
        out: State,
        status: Status,
    ) -> Any:
        """Bind a reusable Warp step to fixed device addresses.

        Args:
            params: Physical parameters.
            state: Initial state.
            control: Commands held during the step.
            out: Independent writable state.
            status: Sticky diagnostics shared by successive launches.

        Returns:
            Prepared Warp operation on the current stream.

        Raises:
            UnsupportedQueryError: If the runtime uses another backend.
        """
        run = self.integrator.runtime
        if run.backend != "warp":
            raise UnsupportedQueryError("Step binding requires Warp")
        return run._ops.bind_step(self.integrator, params, state, control, out, status)
