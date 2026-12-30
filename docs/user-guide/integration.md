# Time integration

After [preparing the model](execution/runtime.md), bind an integration method
to `runtime`. On both JAX and Warp, a fixed step advances the configuration,
velocity, continuous actuator state and clock together. Set the step duration
once with `dt` in seconds. The control command stays constant during the step.

```python
import soromox as smx

params = runtime.parameters()
state = runtime.state(params)
control = runtime.control()
solver = runtime.integrator(smx.LinearlyImplicitEuler(), dt=0.0001)
next_state = solver.step(params, state, control)
```

Fixed methods and JAX Diffrax project the initial guess, intermediate stages
and accepted endpoints automatically. To change the limit of eight position
corrections or the [absolute tolerance](execution/runtime.md), pass
`projection_max_iterations=12` or `projection_tolerance=1e-8` to
`runtime.integrator(...)`. These settings apply separately to each projection.
Projection keeps actuator memory and the clock. Position corrections use
tangent coordinates. Velocity corrections apply an impulse through the
inertia matrix. A failed fixed step preserves the last accepted state in
that world.

Scalar joint limits act as stops. For `CoordinateConstraint` and
`TransmissionCoordinateConstraint`, set `relation="equal"` to hold a value,
`relation="lower"` for a minimum or `relation="upper"` for a maximum.
For a tendon with maximum length 0.2 m, use
`TransmissionCoordinateConstraint("cable", drive, target=-0.2, relation="lower")`.
The tendon coordinate is negative length. A slack cable exerts zero reaction.

Each transmission constraint compares one channel with a constant target.
The channel can vary nonlinearly with configuration, as tendon length
does when a rod bends.

Within a step, the solver estimates impact times by interpolating relative
velocities. It solves simultaneous impacts together. Each impulse changes
the remaining motion and can cause or prevent another impact. The solver
recomputes the sustained reactions after each event and
reuses the inertia and constraint directions from the start of the step.
Reduce the step size when these change rapidly.

A stop can be hit several times in one step. The solver continues until
the interval ends or no further impact is predicted. If an arrival is too
close to the previous one for the remaining time to decrease at the working
precision, the solver reports `NO_CONVERGENCE`. Retry with a smaller `dt`
or higher precision.

## Choose a fixed step method

You can change the method in `runtime.integrator(...)` and use the same calls
to step, record a trajectory and resume it.

| Method | Force evaluation | Configuration update |
|---|---|---|
| Explicit Euler · `smx.ExplicitRungeKutta(stages=(), weights=(1.0,))` | Evaluate all forces at the start of the step. | Use the initial velocity. |
| Semi-implicit Euler · `smx.SemiImplicitEuler()` | Evaluate all forces at the start of the step. | Use the updated velocity. |
| Linearly implicit Euler · `smx.LinearlyImplicitEuler()` | Treat linear passive stiffness and damping implicitly. Evaluate other forces at the start of the step. | Use the updated velocity. |
| Classical Runge–Kutta · `smx.RK4()` | Recompute forces and actuator rates at four stages. | Combine the four stage velocities. |

Choose semi-implicit Euler for a single force evaluation when the step
resolves the elastic motion. If stiffness or damping limits the stable step
size, try linearly implicit Euler. It damps fast oscillations. All three Euler
methods evaluate continuous actuator rates at the start of the step, so
choose `dt` small enough to resolve those rates. For smooth motion, RK4
offers higher accuracy per step at the cost of more force evaluations.

The three Euler methods update velocity as \(v_{n+1}=v_n+h a_{\mathrm{step}}\),
where \(h\) is `dt`. Let \(M\) be the inertia matrix and \(f_n\) the net
generalized force at the initial state, including passive forces. With
passive stiffness \(K\) and damping \(D\), the methods solve

\[
\begin{aligned}
M a_{\mathrm{step}} &= f_n
    && \text{(explicit and semi-implicit Euler)}, \\
(M + hD + h^2K) a_{\mathrm{step}} &= f_n - hK v_n
    && \text{(linearly implicit Euler)}.
\end{aligned}
\]

Semi-implicit and linearly implicit Euler give the same update when
stiffness and damping are zero. Both retract the configuration by
\(h v_{n+1}\), including the orientation of a floating base.
`runtime.forward_dynamics(params, state, control)` evaluates the instantaneous acceleration.

For a light rod carrying heavy links, small changes in the inertia matrix
can have a large effect on acceleration. If the result is sensitive to
precision, prepare the runtime with `dtype="float64"` and compare the
velocities after one step. On JAX, enable 64-bit arrays before preparation.

## Record and resume a rollout

Start from `state` and hold the command for 15 ms. Save one sample at
10 ms, then resume from the accepted endpoint at 15 ms for another 5 ms.

```python
first = solver.rollout(params, state, control, duration=0.015, save_at=[0.01])
rest = solver.resume(first.continuation, params, control, duration=0.005, save_dt=0.001)
```

For fixed steps, choose durations and offsets that are multiples of `dt`.
Use `save_at` for exact offsets or `save_dt` for regular samples including
both endpoints. Omit both for the final sample alone. The continuation
always holds the last accepted state. Resume with the same solver,
parameters and commands. In `rest.times` and `rest.state.q`, the world axis
comes first and the saved time axis comes second.

With `errors="return"`, a failed world keeps its previous state and clock.
Check the returned status before reuse.

## Reuse a fixed step integrator

Reuse the integrator when you change parameter values, initial states,
commands or save times. Each rollout returns independent samples and a
continuation.

=== "JAX"

    JAX reuses the compiled scan for compatible array shapes and schedules.

=== "Warp"

    Warp prepares two alternating steps on the first rollout and reuses their
    launch commands and temporary storage. Changing the stream or switching
    between an explicit control and no control prepares new steps. For repeated
    calls to `step`, allocate a destination once with `out = runtime.allocate_state()`
    and pass `out=out` to each call.

    When distinct models share a Warp execution layout, `rollout` and `resume`
    pack their inputs once per call and advance them together. Access saved
    states and times with `first.state[model]` and `first.times[model]` in
    each model's world order. Status rows and `first.continuation.valid`
    follow the global world order, even when models are interleaved.

See [JAX JIT and Warp CUDA graphs](execution/jit-and-cuda-graphs.md) to
compile or capture a sequence of steps for repeated execution.

## Define a fixed step method

Pass the coefficients of a custom explicit Runge–Kutta method directly to
the runtime. Midpoint predicts the state halfway through the interval,
then uses the midpoint rates to advance the original state.

```python
method = smx.ExplicitRungeKutta(stages=((0.5,),), weights=(0.0, 1.0))
midpoint = runtime.integrator(method, dt=0.0001)
updated = midpoint.step(params, state, control)
```

The first rate uses the initial state. Each row of `stages` supplies one
coefficient per earlier rate. Its sum times `dt` gives the trial time
offset. The final `weights` include every rate and must sum to one.
`smx.RK4()` supplies the classical four-stage coefficients.

For a method with its own numerical driver, implement
`smx.IntegrationMethod.bind(runtime, *, dt)` and return an `smx.Integrator`
with `step`, `rollout` and `resume`. Validate backend support during
binding. Raise `smx.UnsupportedQueryError` for unavailable operations.

## Differentiate a step

The bound method supplies the same update sequence for the forward step and
its derivatives. For both semi-implicit and linearly implicit Euler, a change
in acceleration affects the configuration through the updated velocity.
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

### Sensitivities near impacts

JAX and Warp differentiate the arrival times and impulses in a step.
If two stops exchange order, even the final velocity can jump. At a tie,
grazing impact or ambiguous release, `linearize` can report
`INVALID_DERIVATIVE`. To inspect the two sides, choose a direction that
separates the events. Here `dq` is a native array shaped like `state.q`.

```python
step = solver.query("step", wrt=("state",))
direction = state.tangent(q=dq)
for offset in (-1e-5, 1e-5):
    nearby, linear = step.linearize_at_offset(
        params, state, control, tangents={"state": direction}, offset=offset
    )
    with linear:
        sensitivity = linear.jvp(state=direction)
        print(nearby.v, sensitivity.v)
```

Each recording supports forward and reverse products at the displaced
inputs in storage coordinates. Choose offsets large enough to resolve the
two events at the working precision. Reduce their magnitude and compare
both values and sensitivities. If the limiting values or slopes differ,
there is no single derivative across the switch.

To measure sensitivity over a range of inputs, choose a radius along
the same direction. The following query evaluates two ordinary steps
and returns the slope of the average output as the interval moves.

```python
slope = step.smoothed_directional_derivative(
    params, state, control, tangents={"state": direction}, radius=1e-5
)
print(slope.v)
```

For output \(F(t)\) at offset \(t\), the slope of the uniform average
over \([-r,r]\) is \((F(r)-F(-r))/(2r)\) when both endpoints are
continuous. Choose \(r\) so that \(r\,dq\) represents a meaningful
position uncertainty. A velocity jump of 1 m/s across a 0.2 mm interval
contributes 5,000 s⁻¹ to the slope for a unit displacement direction.
Halving the radius doubles that contribution. The simulation still
enforces hard stops. The averaged slope depends on the direction and
radius and cannot be reused as a linear map for other directions.

For coupled impacts, JAX records sensitivities in constraint space.
Warp reads the impact counts from the device when recording a step
for derivative products. Ordinary steps and CUDA graph replay keep
the counts on the device.

### Derivative modes

Use `derivative_mode` on either `runtime.query(...)` or `solver.query(...)` to
choose how the backend differentiates an operation. Use `modes=("jvp",)`
or `modes=("vjp",)` to request only the products you need. Inspect the
bound choices with `op.explain()`.

| `derivative_mode` | JAX | Warp |
|---|---|---|
| `"mixed"` (default) | Combine JAX differentiation with the implicit solve rule. | Differentiate the force residual and reuse the factors from each stage. |
| `"analytic"` | Reject queries without full analytical coverage. | Support forward dynamics with only `external_force` active. Reject incomplete coverage. |
| `"autodiff"` | Differentiate the underlying operations with JAX. | Use Warp Jets for JVPs and `wp.Tape` for VJPs on the scalar operations of the query. |

For unconstrained motion in mixed mode, each stage retains the acceleration and the factorization
of the matrix used to compute it. For explicit methods and semi-implicit
Euler this matrix is \(M\). For linearly implicit Euler it is
\(M + hD + h^2K\). Both `"mixed"` and `"autodiff"` account for changes
in the matrix and the force correction \(-hKv\) in the implicit step.

For a mixed JVP, differentiate the force balance at the saved acceleration
and solve for its variation. For a mixed VJP, solve with the acceleration
cotangent first, then propagate through the force residual. Both directions
reuse the same factors because the matrix is symmetric. A recursive solve
retains local blocks and, when joints are coupled, the response to each
independent joint mode and the factors of the smaller system. A dense
solve retains the Cholesky factor.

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
adaptive = runtime.integrator(method, dt=0.0001)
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
