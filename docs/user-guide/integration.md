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

Pass the coefficients of a custom explicit Runge–Kutta method directly to
the runtime. Midpoint predicts the state halfway through the interval,
then uses the midpoint rates to advance the original state.

```python
method = smx.ExplicitRungeKutta(stages=((0.5,),), weights=(0.0, 1.0))
midpoint = run.integrator(method, dt=0.0001)
updated = midpoint.step(params, state, control)
```

The first rate uses the initial state. Each row of `stages` supplies one
coefficient per earlier rate. Its sum times `dt` gives the trial time
offset. The final `weights` include every rate and must sum to one.
`smx.RK4()` supplies the classical four-stage coefficients.

Explicit Euler and semi-implicit Euler each evaluate rates once. Explicit
Euler advances the configuration with the original velocity. Semi-implicit
Euler first updates velocity and continuous actuator memory, then advances
the configuration with the updated velocity. Both commit all fields together.

```python
explicit = smx.ExplicitRungeKutta(stages=(), weights=(1.0,))
solver = run.integrator(explicit, dt=0.0001)
partitioned = run.integrator(smx.SemiImplicitEuler(), dt=0.0001)
```

For a method with its own numerical driver, implement
`smx.IntegrationMethod.bind(runtime, *, dt)` and return an `smx.Integrator`
with `step`, `rollout` and `resume`. Validate backend support during
binding. Raise `smx.UnsupportedQueryError` for unavailable operations.

## Differentiate a step

Select active inputs at binding. For a homogeneous runtime and a rod handle
`link`, use the input density itself as a direction to measure the response
to a fractional density change. Both backends accept the same code.

```python
density = model.parameters[link].density
op = solver.query("step", modes=("jvp", "vjp"), wrt=(density,))
result, linear = op.linearize(params, state, control)
with linear:
    direction = params.tangent({density: params[link].density})
    delta = linear.jvp(params=direction)
    gradient = linear.vjp(result.tangent(v=result.v)).params[link].density
```

The reverse product differentiates half the summed squared velocity.
A shared density has a single gradient row summed across worlds. Keep the
inputs intact until the recording closes. Use `derivatives="mixed"` for
the implicit JAX solve rule or Warp recording. JAX also supports
`derivatives="autodiff"`. Requests for unavailable strict policies raise
`UnsupportedQueryError`. Warp recordings store local partial derivatives for
every world. Start with small batches. Bounded commands and distinct frame
coordinates across worlds currently require additional Warp derivative rules.
