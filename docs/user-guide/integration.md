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
When distinct models share a Warp execution layout, `rollout` and `resume`
pack their inputs once per call and advance them together. Access saved states
and times with `result.state[model]` and `result.times[model]` in each model's
world order. Status rows and `result.continuation.valid` follow the original
global world order, even when models are interleaved.

JAX reuses its compiled scan for compatible array shapes and schedules.
See [JAX JIT and Warp CUDA graphs](execution/jit-and-cuda-graphs.md) to
compile or capture a sequence of steps for repeated execution.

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

## Integrate stiff rods and joints

Use `LinearlyImplicitEuler` when elastic forces or joint damping limit the
stable step size. The call is the same on JAX and Warp.

```python
solver = run.integrator(smx.LinearlyImplicitEuler(), dt=0.001)
next_state = solver.step(params, state, control)
trajectory = solver.rollout(params, state, control, duration=0.1, save_dt=0.01)
```

For a step of duration \(h\), let \(f\) be the net generalized force at
the initial state, including passive forces. With inertia \(M\), passive
stiffness \(K\) and damping \(D\), the method solves

\[
(M + h D + h^2 K)\,a_{\mathrm{step}} = f - h K v.
\]

The new velocity is \(v + h a_{\mathrm{step}}\). The configuration advances
by retracting the new velocity times \(h\), including at a floating base.
The method evaluates actuator effort and continuous filter rates at the
initial state. Choose a step small enough to resolve these explicit rates.
This first order method damps fast oscillations. With zero stiffness and
damping it gives the same update as `SemiImplicitEuler`.

Both dense and recursive solvers include the passive response in the
factorization. For a `JointImpedance` with off-diagonal stiffness or damping,
prepare the runtime with `forward_dynamics_solver="dense"`. The recursive
solver rejects this coupling when you bind the integrator.
`run.forward_dynamics` always returns the instantaneous acceleration.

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
For `LinearlyImplicitEuler`, the factors belong to the effective matrix
\(M + hD + h^2K\). Both derivative modes account for changes in this
matrix and the force correction \(-hKv\).

The Warp solver reuses temporary arrays during a step. To preserve the
inputs needed for reverse mode, the linearization saves each operation's
operands independently before running the tape. Both directions then
apply the chain rule in dependency order. Repeated products reuse the
local derivatives until the linearization closes.

JAX linearizes homogeneous batches. Warp also accepts heterogeneous batches.
The expression recorder packs compatible builds of a common specification
together. Model handles select the original rows. Pass loads or accelerations
as dictionaries keyed by model when differentiating heterogeneous queries.
Bounded effort derivatives remain unsupported.

For a Warp batch containing three occurrences of `short` and two of `long`,
select the density of the first link on the short model and both links on
the long model. The trailing comma retains a one-column entity axis.

```python
fields = (short.parameters[a,].density, long.parameters[a, b].density)
query = solver.query("step", wrt=fields)
result, linear = query.linearize(params, state, control)
with linear:
    direction = params.tangent({
        fields[0]: params[short].link_density,
        fields[1]: params[long].link_density,
    })
    variation = linear.jvp(params=direction)
    seed = result.tangent()
    seed[short].v.fill_(1.0)
    seed[long].v.fill_(1.0)
    gradient = linear.vjp(seed).params
```

If short densities vary per world and long densities are shared, the two
`link_density` gradients have shapes `(3, 1)` and `(1, 2)`. The second
sums contributions from both long worlds. Per-world frame samples are
packed as inactive inputs. Storage grows with the number of worlds and
recorded operations. Autodiff retains separate partials for each direction.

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
