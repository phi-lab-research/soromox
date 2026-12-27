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
Omit both for the final sample alone. The example records the state at
10 ms and resumes at 15 ms. The second result contains six samples from
15 to 20 ms. Inspect `rest.times` and `rest.state.q` with world first
and saved time second. Use the same solver, parameters and commands to resume.
