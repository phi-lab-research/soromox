# JAX JIT and Warp CUDA graphs

When a loop repeats the same operations, prepare them once before the loop.
JAX compiles a function that accepts new array values on each call. Warp
records a sequence of GPU operations that reads and writes the same buffers
on each launch.

## Advance the same pendulum twice

Build one pendulum and run it in two worlds. Each call advances three
[fixed steps](../integration.md) of 1 ms. After two calls each world has
advanced 6 ms.

```python
import soromox as smx
from soromox.model import presets

model = presets.pendulum(lengths=(0.2,), masses=(0.1,)).build()
```

=== "JAX"

    ```python
    import jax

    run = model.prepare(backend="jax", num_worlds=2)
    params = run.parameters()
    state = run.state(params)
    control = run.control()
    solver = run.integrator(smx.RK4(), dt=0.001)

    @jax.jit
    def advance(params, state, control):
        history, status = solver.rollout(
            params, state, control, duration=3 * solver.dt, errors="return"
        )
        return history.continuation.state, status

    for _ in range(2):
        state, status = advance(params, state, control)
        status.raise_if_failed()
    ```

    The first call traces and compiles the function. Pass the returned
    state to the next call. Keep the function and schedule fixed and pass
    changing values as arguments. New array shapes or dtypes can trigger
    recompilation. The rollout already compiles its scan. Wrapping the
    function in `jax.jit` also lets you compile surrounding calculations,
    such as computing a control input. If you need only the final state,
    omit `save_at` and `save_dt`. Returning the endpoint and status inside
    `jax.jit` lets JAX discard unused trajectory outputs.

=== "Warp"

    ```python
    run = model.prepare(backend="warp", device="cuda:0", num_worlds=2)
    params = run.parameters()
    state = run.state(params)
    control = run.control()
    solver = run.integrator(smx.RK4(), dt=0.001)

    status = run.status()
    graph = solver.capture(params, state, control, steps=3, status=status)
    for _ in range(2):
        graph.launch()
        status.raise_if_failed()
    ```

    Capture returns a `CudaGraph` and requires a CUDA device. The integrator warms up the operations
    and restores the initial state. Each launch writes the endpoint back
    to `state`, even for an odd number of steps. Update parameters, commands
    or initial rows in place with `assign`. Capture again after replacing
    storage or changing streams. See [reusing a graph after model replacement](runtime.md#reuse-a-captured-step-sequence).

Both examples check [diagnostics](runtime.md#diagnostics) on the host
after each call. On a failed step the affected world keeps its last accepted
state while other worlds continue. Warp clears diagnostics once per replay.
Read `status.step` for the first failing step (counting from zero) and
`status.time` for its input clock in seconds.

## Bind Warp steps to explicit buffers

Use `solver.query("step").bind(...)` when you want to choose the input and
output buffers for each step. Each step must read the preceding output.
Use one method, step duration, stream and status object for the sequence.

Continue with the Warp setup above. This example starts a fresh pendulum
and takes two steps. Warmup executes both steps, so reset the pendulum's
angle, velocity and clock in place before launching the pair.

```python
state = run.state(params)
scratch = run.allocate_state()
status = run.status()
step = solver.query("step")
first = step.bind(params, state, control, out=scratch, status=status)
second = step.bind(params, scratch, control, out=state, status=status)
first.warmup()
second.warmup()
state.q.zero_()
state.v.zero_()
state.time.zero_()

if first.is_graphable() and second.is_graphable():
    pair = first.capture(second)
    pair.launch()
else:
    status.clear()
    first.launch()
    second.launch()
status.raise_if_failed()
```

The pair leaves its result in `state`. On Warp CPU, prepare the runtime
with `device="cpu"` and use this binding example directly. The individual
launches work without graph capture. For a mechanism with actuator memory
or a nonzero initial configuration, restore all its starting values after
warmup. With raw `wp.ScopedCapture`, record the status clear and keep every
binding alive until the last replay.

## Replay Warp derivative products

For repeated directions at a [fixed linearization point](../integration.md#differentiate-a-step),
use `linear.bind_jvp(state=direction)` or `linear.bind_vjp(seed=seed)`.
Warm up and capture each operation, then update the seed buffers in place.
Keep the linearization open until the last launch. Changing the primal
point requires a fresh recording.
