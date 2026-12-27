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

The bound method supplies the same update sequence for the forward step and
its derivatives. For example, a change in acceleration affects the current
configuration update in semi-implicit Euler through the updated velocity.
Select active inputs at binding. For a homogeneous runtime and a rod handle
`link`, use the input density itself as a direction to measure the response
to a fractional density change. Both backends accept the same code.

```python
density = model.parameters[link].density
op = solver.query(
    "step", derivative_mode="autodiff", modes=("jvp", "vjp"), wrt=(density,)
)
result, linear = op.linearize(params, state, control)
with linear:
    direction = params.tangent({density: params[link].density})
    delta = linear.jvp(params=direction)
    gradient = linear.vjp(result.tangent(v=result.v)).params[link].density
```

The reverse product differentiates half the summed squared velocity.
A shared density has a single gradient row summed across worlds. Keep the
inputs intact until the recording closes.

Use `derivative_mode` on either `run.query(...)` or `solver.query(...)` to
choose how the backend differentiates an operation. Use `modes=("jvp",)`
or `modes=("vjp",)` to request only the products you need. Inspect the
bound choices with `op.explain()`.

| `derivative_mode` | JAX | Warp |
|---|---|---|
| `"mixed"` (default) | Combine JAX differentiation with the implicit solve rule. | Differentiate the force residual and reuse each stage's inertia factors. |
| `"analytic"` | Reject queries without full analytical coverage. | Support forward dynamics with only `external_force` active. Reject incomplete coverage. |
| `"autodiff"` | Differentiate the underlying operations with JAX. | Use Warp Jets for JVPs and `wp.Tape` for VJPs on the scalar operations of the query. |

In mixed mode, each stage retains its solved acceleration and the factors
from the selected forward solver. At that acceleration, differentiate
applied effort minus inverse dynamics. For a JVP, solve for the acceleration
variation using this change in effort. For a VJP, solve with the acceleration
cotangent first, then propagate through the force residual. Both directions
reuse the same factors because the inertia matrix is symmetric. A recursive
solve retains local blocks and a dense solve retains the Cholesky factor.

The Warp solver reuses temporary arrays during a step. To preserve the
inputs needed for reverse mode, the linearization saves each operation's
operands independently before running the tape. Both directions then
apply the chain rule in dependency order. Repeated products reuse the
local derivatives until the linearization closes.

Use a homogeneous batch for linearization. Warp storage grows with the
number of worlds and recorded operations. Requesting both directions in
`"autodiff"` mode retains two sets of local derivatives. Bounded efforts
and frame coordinates that vary across worlds currently raise
`UnsupportedQueryError` on the Warp expression path.

For a free base, request a tangent linearization to vary the rotation with
three coordinates. The following direction corresponds to an infinitesimal
shift along the current velocity. The output variation uses the same
velocity width for its configuration.

```python
op = solver.query("step", coordinates="tangent", wrt=("state",))
direction = state.tangent(coordinates="tangent", q=state.v)
result, delta = op.jvp(params, state, control, tangents={"state": direction})
assert delta.q.shape == state.v.shape
```

## Adaptive integration on JAX

Pass the native solver, PID controller and adjoint to `Diffrax`. The
bound `dt` sets the first trial size. The controller chooses later steps.
Each world adapts independently.

```python
import diffrax as dfx

method = smx.Diffrax(
    solver=dfx.Tsit5(),
    stepsize_controller=dfx.PIDController(rtol=1e-6, atol=1e-8),
    adjoint=dfx.RecursiveCheckpointAdjoint(),
    max_steps=4096,
)
adaptive = run.integrator(method, dt=0.0001)
first = adaptive.rollout(params, state, control, duration=0.015, save_at=[0.01])
rest = adaptive.resume(first.continuation, params, control, duration=0.005)
history = first.continuation.solver_state
```

The first sample is interpolated at 10 ms. The checkpoint retains the
15 ms endpoint, the solver and controller caches, jump flag and next
proposed step. Inspect `history.accepted`, `history.rejected` and
`history.next_dt` for each world. Resume only with the same continuous
problem. Use `rollout` to start afresh after a discontinuity.

Supported solvers are Tsit5, Dopri5 and Bosh3 with a PID controller.
Use RecursiveCheckpointAdjoint for reverse differentiation, ForwardMode
for directional products, or DirectAdjoint for both. Adaptive integration
requires a duration. Calling `step` raises `UnsupportedQueryError`.
