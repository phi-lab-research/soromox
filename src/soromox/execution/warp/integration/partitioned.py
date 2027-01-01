"""Velocity and configuration updates in private Warp trial storage."""

from ...actuation.queries import StateDerivative
from ...arrays import State
from ...integration.partitioned import compose_partitioned_step
from .cuda.partitioned import try_fused_euler_step_cuda, try_launch_partitioned_step
from .state_updates import add_rate, destination


def kick(
    state: State, rate: StateDerivative, dt: float, *, out: State | None = None
) -> State:
    """Advance velocity and actuator memory from the same initial rates.

    Args:
        state: Accepted state.
        rate: Configuration, velocity and actuator rates.
        dt: Step duration in seconds.
        out: Optional private trial state to fill in place.

    Returns:
        Trial state with velocity and actuator fields written for the drift.
    """
    updated = destination(state, out)
    packed = try_launch_partitioned_step(state, updated, rate, dt)
    for model in state.runtime.groups:
        for name, field in (
            ("v", rate.v_dot),
            ("actuator_state", rate.actuator_state_dot),
        ):
            if packed and name == "v":
                continue
            key = model, None, name
            values = field[model] if isinstance(field, dict) else field
            add_rate(state._leaves[key], values, dt, updated._leaves[key])
    return updated


def drift(state: State, updated: State, dt: float) -> State:
    """Finish a trial by retracting with the updated velocity.

    Args:
        state: Accepted state supplying the original configuration.
        updated: Private fields from the kick.
        dt: Step duration in seconds.

    Returns:
        The updated trial buffer after writing its configuration and clock.
    """
    if try_launch_partitioned_step(state, updated, None, dt):
        return updated
    for model in state.runtime.groups:
        q = state._leaves[model, None, "q"]
        velocity = updated._leaves[model, None, "v"]
        out = updated._leaves[model, None, "q"]
        updated._leaves[model, None, "q"] = (
            state.runtime._ops.apply_configuration_operation(
                q,
                velocity,
                "retract",
                has_free_root=model.spec.root_joint.kind == "free",
                scale=dt,
                out=out,
            )
        )
        time = state._leaves[model, None, "time"]
        add_rate(time, time, dt, updated._leaves[model, None, "time"], clock=True)
    return updated


def partitioned_step(
    state: State, rate: StateDerivative, dt: float, *, out: State | None = None
) -> State:
    """Advance a partitioned Euler step with one CUDA launch when possible.

    Args:
        state: Accepted state.
        rate: Coupled derivative at the interval start.
        dt: Duration in seconds.
        out: Optional private trial buffer.

    Returns:
        Complete trial including configuration, memory and clock.
    """
    if out is not None and try_fused_euler_step_cuda(state, out, rate, dt):
        return out
    return compose_partitioned_step(kick, drift, state, rate, dt, out=out)
