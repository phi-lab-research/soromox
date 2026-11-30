# GVS Warp Integration API

!!! warning "Integration API"
    SoRoMoX users should call the public `GVS` kinematics and dynamics methods.
    The symbols on this page are intended for packages that reuse the GVS
    kinematics, dynamics, or actuation pipelines with preallocated Warp
    buffers.

## Batch layouts and naming

| Entry points | Input layout |
| --- | --- |
| `homogeneous_*_kernel` | One `*Data` struct passed directly, referencing a rectangular batch with common structural dimensions and coordinate layout. |
| `launch_homogeneous_*` | Array arguments at the JAX boundary; the launcher assembles the shared struct and launches the homogeneous kernel. |
| `packed_*_kernel` | Per-world `*Data` structs and an INT32 work map; each world may have its own structure and parameters. Most maps use `(world_index, local_index, 0)`; chain projection uses entry ranges as described below. |
| `launch_packed_mixed_chain` | Packed descriptors and prepared chain/projection work maps; selects CPU inline assembly or CUDA sweep plus parallel projection. |
| `*_at` | Shared numerical functions with explicit indices into the supplied array views. |

Values can vary by world when their arrays carry a world axis. Other inputs
are shared: for example, homogeneous cell kernels share bases and geometry,
and homogeneous chain kernels share weighted masses and gravity. Each symbol
documents its sharing rules, indexing and launch dimensions. Callers retain
all referenced arrays. Packed descriptors may share matching model arrays.

The same struct type serves both kernel families. A homogeneous kernel receives
one struct whose batched fields span all `E` worlds. A packed kernel receives an
array of these structs, each containing one world's views (`E = 1`). Homogeneous
kernels compute indices directly from the launch grid; packed kernels select a
descriptor through the work map.

Native callers can bind a struct once and reuse it while its array views remain
valid. Assign fields on the host before launching, and keep the referenced arrays
alive throughout CUDA graph use. Updating array contents preserves the binding;
replacing an allocation requires rebinding the field and recapturing graphs that
use the old allocation.

## Packed chain dynamics

Use `launch_packed_mixed_chain` for native dynamics on either repeated or
heterogeneous robot models. CUDA executes a recursive spatial sweep followed by
parallel projection of the upper mass triangle and both generalized forces.
It shares the projection arithmetic with the homogeneous CUDA launchers. CPU
execution retains the single inline assembly kernel.

Prepare two work maps once, outside numerical evaluation and graph capture:

```python
chain_work = wp.array(
    [(world, 0, 0) for world in range(len(velocity_counts))],
    dtype=wp.vec3i, device=device,
)
projection_work = wp.array(
    make_packed_chain_projection_work(velocity_counts),
    dtype=wp.vec3i, device=device,
)
# Each descriptor's lanes_per_block[0] must equal block_dim.
launch_packed_mixed_chain(
    descriptors, chain_work, is_floating, projection_work,
    block_dim=64 if device.is_cuda else 1,
)
```

`velocity_counts` includes six root velocities for each floating world.
Projection triples are `(world, first_entry, end_entry)` and cover at most 128
entries. Each world has `n*(n+1)//2 + 2*n` entries; the helper emits only the
necessary tiles, including partial final tiles. Different world sizes require
neither padded matrices nor separate launches per morphology. Both maps may be
reordered independently. For a subset launch, filter both maps to the same
worlds and cover each selected world's output entries exactly once.

Keep the descriptors, work maps, flags and every referenced allocation alive.
The launcher allocates nothing, performs no host/device copies and supports
CUDA graph capture. CUDA sweep blocks support multiples of 32 through 256;
the packed mixed kernel's register requirements prevent using the 320-thread
homogeneous default for large models. The default of 64 works for all sizes
through column striding. CPU descriptors require one lane and may omit the
projection map by passing `None`.

`packed_mixed_chain_kernel` remains the inline primitive for existing callers.
CUDA integrations should use the launcher or explicitly sequence
`packed_mixed_chain_sweep_kernel` and `packed_mixed_chain_projection_kernel`.
The deferred sweep alone does not write the final mass and force outputs.

## Linear-threadlike actuation

`GVSThreadlikeOperands.from_model(robot)` exposes the ordered built-in linear
routing data together with interior body quadrature, link strain bases and
reference strains, pre-scaled link bases, physical quadrature coordinates and
weights, segment spans, and link-local/global coordinate maps.
`GVSThreadlikeShapes` specifies the shared caller-owned strain workspace
`(E, S, Q, 6)`, matrix output `(E, D, A)`, and fused-force output `(E, D)`.

The exact launch sequences are:

1. `launch_homogeneous_gvs_threadlike_actuation_matrix(...)` prepares every quadrature
   strain once in `(E, S, Q, 6)`, then integrates and writes every matrix entry.
2. `launch_homogeneous_gvs_threadlike_actuation_force(...)` prepares the same workspace,
   applies `coordinate_scale[path] * controls[e, path]`, and reduces paths
   directly into `(E, D)`. CUDA uses one 128-lane block per environment and
   segment; Warp CPU uses a scalar-coordinate kernel.

Both second stages explicitly write inactive paths and joint-only coordinates
as zero, so neither sequence requires a separate output-clear launch. Matrix
and force calls may reuse the same strain workspace when they do not overlap.

Floating-point inputs, workspaces, and outputs are FP64; coordinate maps and
path spans are INT32. Callers own and retain all Warp views and buffers.
Neither launcher allocates, calls JAX, synchronizes, or transfers data, and
both two-launch sequences may be captured in a CUDA graph. Environment,
segment, link-DOF, quadrature, and path dimensions remain runtime-shaped. The
normalization test is exactly
`norm > global_eps`; a collapsed tangent contributes zero, matching JAX.

::: soromox.execution.warp.gvs
    options:
      show_root_heading: true
      show_source: false
      heading_level: 2
      members_order: source
      docstring_section_style: table
