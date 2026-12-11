# Backend Configuration

!!! note "Usually no direct interaction is required"
    Keep each system's defaults unless application-level profiling demonstrates
    that a different inertia assembly or Warp block size is beneficial on the target hardware.

For GVS, `GVSBackendParams(jax_inertia_assembly="auto", warp_block_dim=64)`
also controls JAX inertia assembly. Use `"recursive"` to accumulate subtree
wrenches or `"projection"` to contract body Jacobians with inertia actions.
Both compute the same mass matrix and inertial forces. Projection uses more
intermediate storage as the coordinate count grows; on CUDA it also uses a
parallel motion prefix.

`"auto"` selects projection on CUDA and recursive assembly on other platforms,
independently of segment count, velocity count, or strain family. Explicit
selection remains available for applications that benefit from the other method;
for example, projection can accelerate small CPU inertia-term queries. This
choice does not change fixed-basis sampling or material caches. CPU forward
dynamics normally uses the spatial inertia solver, independently of this dense
assembly setting.

::: soromox.execution.config
    options:
      show_root_heading: true
      show_source: false
      heading_level: 2
      members:
        - GVSBackendParams
        - PCSBackendParams
        - DEFAULT_GVS_BLOCK_DIM
        - DEFAULT_GVS_LARGE_BLOCK_DIM
        - DEFAULT_PLANAR_PCS_BLOCK_DIM
        - DEFAULT_PCS_BLOCK_DIM
