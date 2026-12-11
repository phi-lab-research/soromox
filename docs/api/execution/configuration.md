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

`"auto"` currently selects projection on CUDA through 96 velocity coordinates,
and on CPU for configuration-dependent models through 48 coordinates. Other
layouts use recursive assembly. These thresholds are empirical defaults; use
an explicit choice when profiling a particular robot and device. They do not
change the fixed-basis sampling or material caches.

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
