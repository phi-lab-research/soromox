# Backend Configuration

!!! note "Usually no direct interaction is required"
    Keep each system's defaults unless application-level profiling demonstrates
    that a different inertia assembly or Warp block size is beneficial on the target hardware.

`GVSBackendParams.jax_inertia_assembly` selects `"recursive"` or `"projection"`
for dense JAX inertia terms. `"auto"` uses projection on CUDA and recursive
assembly elsewhere, independently of model size or strain parameterization.
The `inertia_solver` setting controls the forward-dynamics solve separately:
JAX CPU uses spatial elimination by default, so it does not assemble a dense
inertia matrix. `warp_block_dim` controls native Warp launch sizing.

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
