# Time integration

After [preparing the model](execution/runtime.md), choose the duration
of one step in seconds. The command stays constant during a step. The
mechanical state, time and continuous filter values advance together.

```python
import soromox as smx

params = run.parameters()
state = run.state(params)
control = run.control()
solver = run.integrator(smx.RK4(), dt=0.0001)
next_state = solver.step(params, state, control)
first = solver.rollout(params, state, control, duration=0.015, save_at=[0.01])
rest = solver.resume(first.continuation, params, control, duration=0.005, save_dt=0.001)
```

RK4 samples four trial stages. With `smx.SemiImplicitEuler()` the initial
rates advance the velocity and filter state, then the new velocity advances
the configuration. On Warp, pass `out=run.allocate_state()` to `step` to write
to an independent reusable state. With `errors="return"`, a failed world
keeps its previous state and clock. Check the returned status before reuse.

Reuse the same integrator for repeated rollouts. Warp prepares two alternating
steps on the first call and reuses their launch commands and temporary storage.
You can change parameter values, initial states, commands and save times.
Changing the stream or switching between an explicit control and no control
prepares new steps. Each call returns independent samples and a continuation.
JAX reuses its compiled scan for compatible array shapes and schedules.

For fixed steps, choose durations and offsets that are multiples of `dt`.
`save_at` selects exact offsets and `save_dt` includes both endpoints.
Omit both for the final sample alone. The continuation always holds the last
accepted state, even when the save grid omits that endpoint. Resume with the
same solver, parameters and commands. In `rest.times` and `rest.state.q`, the
world axis comes first and the saved time axis comes second.

## Define a fixed step method

Both backends accept a class with a `bind(runtime, *, dt)` method. This is
the `smx.IntegrationMethod` protocol. The runtime calls it once when you
choose an integrator. A method can check backend support there and raise
`smx.UnsupportedQueryError` before any numerical work begins.

For an explicit Runge–Kutta method, return a `smx.FixedStepIntegrator`.
The midpoint method evaluates the coupled rates at the start, uses them
to predict a state halfway through the step, and advances the original
state with the midpoint rates.

```python
class Midpoint:
    def bind(self, runtime: smx.ModelRuntime, *, dt: float) -> smx.FixedStepIntegrator:
        return smx.FixedStepIntegrator(
            runtime,
            dt,
            stages=((0.5,),),
            weights=(0.0, 1.0),
        )


midpoint = run.integrator(Midpoint(), dt=0.0001)
updated = midpoint.step(params, state, control)
```

The solver evaluates the first rate at the initial state. Each row of `stages`
supplies one coefficient per earlier rate. Multiply the row sum by `dt`
to get the trial time offset. The final `weights` include every rate and
must sum to one. Keep the coefficients fixed after binding. JAX traces the
stage sequence and Warp reserves storage for each rate. The shared driver
handles coupled actuator states, failed rows, saves and restarts.

For a method with its own numerical driver, return an object implementing
`smx.Integrator`. It provides `step`, `rollout` and `resume`, including
the same error policy and continuation ownership. Raise
`smx.UnsupportedQueryError` for operations the driver cannot perform.
