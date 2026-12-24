# Model runtime

A built model defines coordinate order. Prepare it once to choose precision,
device and world count. Preparation selects one numerical library. Each query
checks support for every world before launching any work.

=== "JAX"

    ```python
    run = model.prepare(backend="jax", device="cpu", num_worlds=2)
    ```

=== "Warp"

    ```python
    run = model.prepare(backend="warp", device="cpu", num_worlds=2)
    ```

Omit the device for the library default. Use `cuda:0` for the first GPU.
The default precision is `float32`. Enable `jax_enable_x64` in JAX before
requesting `dtype="float64"`.

Use `run.explain("forward_kinematics")` to inspect support and
`run.query("forward_kinematics")` to obtain the operation. Unsupported
operations raise `UnsupportedQueryError`, including branches and closures.
A pose has no time step dependency. A viewer can call
`GeometryRequest(layers=("centerline",)).bind(run)` from
`soromox.rendering.geometry` to check its requirements.

Eager queries raise `NumericalError` on a failed world. Pass
`errors="return"` to get the value and device status. Call
`status.raise_if_failed()` outside JAX transformations. Invalid arguments
and unavailable operations always fail during validation.
