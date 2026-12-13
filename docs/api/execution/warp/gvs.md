# GVS Warp Integration API

!!! warning "Integration API"
    SoRoMoX users should call the public `GVS` kinematics and dynamics methods.
    Use this API to integrate GVS with a Warp simulation that manages its
    own buffers or records gradients with `wp.Tape`.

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

## Configuration-dependent strain

Built-in strain parameterizations support native sampling, fixed/floating
dynamics, point kinematics, directional derivatives, and fixed-routing
threadlike actuation. Fixed-basis models use cached sparse samples. Custom
parameterizations require a native implementation; configuration-dependent
straight-span relative kinematics requires JAX.

`GVSOperands.from_model` and `GVSKinematicsOperands.from_model` provide
`strain_parameterization` metadata. Convert it with `native_strain_data`, retain
the descriptor, and bind it to `GVSCellTermsData.strain` for parameterized cell
kernels. Directional launchers accept it as `strain_parameterization=`.

## Native recorded differentiation

For ordinary forward evaluation, use the public `GVS` methods with
`backend="warp"`. For gradients inside a Warp simulation, call the recorded
evaluators inside `wp.Tape`. They use the same forward operators and keep the
intermediate values needed for differentiation. Reuse the evaluators across
steps and keep inputs unchanged until the backward pass finishes.

For a fixed base, use FP64 Warp arrays `q_wp` and `qd_wp` with one row and
`requires_grad=True`. Place the evaluators on the same device as the inputs.

```python
import warp as wp

from soromox.execution.warp.gvs import (
    DifferentiableGVSDynamics,
    DifferentiableGVSMaterial,
    GVSMaterialOperands,
    GVSOperands,
)

dynamics = DifferentiableGVSDynamics(
    GVSOperands.from_model(robot, block_dim=1), device=q_wp.device
)
material = DifferentiableGVSMaterial(
    GVSMaterialOperands.from_model(robot), device=q_wp.device
)
with wp.Tape() as tape:
    inertia, bias, gravity = dynamics.evaluate(q_wp, qd_wp)
    energy, elastic_force, damping = material.evaluate(q_wp)
```

For a floating base, use `GVSFloatingOperands` and pass `floating=True` to
the dynamics evaluator. Pass only internal coordinates to the material evaluator.

**Sample poses and Jacobians.** To differentiate points along the same rod,
retain the dynamics history and pass it to the kinematics evaluator. Specify
`samples` in meters along the original rod. Each point stays at the same
fraction of its segment as lengths change.

```python
from soromox.execution.warp.gvs import (
    DifferentiableGVSDynamicsBatch,
    DifferentiableGVSKinematics,
)

batch = DifferentiableGVSDynamicsBatch([dynamics], retain_kinematics=True)
kinematics = DifferentiableGVSKinematics(robot, samples, dynamics)
with wp.Tape() as tape:
    result = batch.evaluate([q_wp], [qd_wp])[0]
    poses, jacobians = kinematics.evaluate(q_wp, result[3:])
```

Use `DifferentiableGVSKinematicsBatch` for rods with different models or
sample counts. When differentiating segment lengths, pass the same prepared
parameters to both evaluators.

**Physical parameters.** For gradients of geometry, inertia or isotropic material
properties, use `GVSDesignParameters` or `GVSDesignParametersBatch`. After edits,
call `validate()` outside the tape and `prepare()` inside it. Pass the prepared values
as `parameters=` to the evaluators. Rods sharing a parameter object sum their
gradients. For coupled sectional laws, use `GVSMaterialOperands.from_model(robot)`.

For repeated forward steps, call `refresh()` on the parameter batch outside
the tape to update existing buffers. If a step needs both forward and recorded
values, call `prepare_and_refresh()` inside the tape to get both in one pass.

**Repeated gradients.** Use `RecordedSeeds` from
`soromox.execution.warp.common.recorded` to reuse output seeds across tapes.
For CUDA graph replay, use `RecordedGraph` from the same module. Update inputs
in place and include accumulated energy buffers in `zero=`.

## Packed chain dynamics

Use `launch_packed_mixed_chain` for CPU or CUDA dynamics on identical or
heterogeneous models. Prepare `GVSMixedChainData` descriptors once. Create the
chain work array with `make_packed_chain_sweep_work(velocity_counts, block_dim)`
and the projection work array with
`make_packed_chain_projection_work(velocity_counts)` and `dtype=wp.vec3i`;
counts include floating-base velocities. For subset evaluation, select the
same worlds in both work maps.

Keep all referenced arrays alive, including during CUDA graph replay. Set each
descriptor's `lanes_per_block[0]` to the launch block size: one for CPU, or a
multiple of 32 through 256 for CUDA (default 64). The projection map may be
`None` on CPU. The generated API reference below describes each buffer.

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
