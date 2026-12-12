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

```python
import warp as wp

from soromox.execution.warp.gvs import (
    GVSOperands, DifferentiableGVSDynamics,
    GVSMaterialOperands, DifferentiableGVSMaterial,
)

# Prepare outside the Tape; q_wp/qd_wp are FP64 native arrays with gradients.
dynamics = DifferentiableGVSDynamics(GVSOperands.from_model(robot, block_dim=1))
material = DifferentiableGVSMaterial(GVSMaterialOperands.from_model(robot))
with wp.Tape() as tape:
    inertia, bias, gravity = dynamics.evaluate(q_wp, qd_wp)
    energy, elastic_force, damping = material.evaluate(q_wp)
```

This example uses internal fixed-base coordinates. Use `GVSFloatingOperands`
and `floating=True` for recorded floating dynamics. The material evaluator takes
internal coordinates, with floating-base padding handled by the high-level model.
`DifferentiableGVSDynamicsBatch` and `DifferentiableGVSThreadlikeBatch` share
launches across heterogeneous models. Every evaluation retains fresh intermediates;
keep its inputs unchanged until backward completes. Reuse evaluators across
recordings to reuse descriptor layouts; each evaluation still owns independent
intermediates. Call `tape.reset()` to clear gradients and replace the Tape between
optimization iterations to release intermediate references retained by Warp 1.19.

For contact kinematics, construct `DifferentiableGVSDynamicsBatch(evaluators,
retain_kinematics=True)`. Its per-rod result adds the node Jacobians and joint/cell
inverse adjoints after the three dynamics terms. Pass `result[3:]` to
`DifferentiableGVSKinematics(robot, samples, evaluator).evaluate(q, history,
parameters=prepared)` to obtain retained sample poses and inertial Jacobians.
Samples keep their original segment identity and normalized position as design
lengths change. This reuses dynamics histories and the ordinary sample formulas;
regular dynamics evaluations do not retain these additional outputs. For heterogeneous
rods, use `DifferentiableGVSKinematicsBatch(evaluators).evaluate(q, histories,
parameters=prepared)` to share three launches and one retained workspace across
different models and sample counts. Single-rod evaluation uses the same schedule.

For many output arrays, reuse `RecordedSeeds(cotangents)` from
`execution.warp.common.recorded` and call `seeds.backward(tape, outputs)`.
Disjoint contiguous FP64 outputs use one packed seed assignment; output shapes
may differ. Other layouts and overlapping storage retain Warp's ordered assignment
behavior. Keep seed arrays alive and rebuild the plan if their addresses, shapes
or devices change.

`GVSDesignParameters` and `GVSDesignParametersBatch` prepare differentiable
physical leaves: length, density, section-profile coefficients, Young's/shear
moduli and damping, plus explicit sectional/tip inertia where applicable.
Repeated parameter objects sum gradients across their rods; distinct objects
retain independent gradients. Each object's physical leaves share one allocation
with disjoint views; batched Tape reset clears independent adjoint allocations
in one launch. Prepared workspace views are created when accessed and remain owned
by their recording. Record `prepare()` inside the Tape and pass its result as
`parameters=` to the evaluator. Sectional outputs `elastic_diag` and
`viscous_diag` support configuration-dependent material projection; constant
projected matrices apply only to affine strain parameterizations. Direct dense
material operands support sectional laws beyond this isotropic preparation API.

`RecordedGraph` in `execution.warp.common.recorded` captures a completed native
Tape on CUDA. Update array contents in place between `launch()` calls. Include
material energy buffers in its `zero=` argument because they accumulate point
contributions. Ordinary forward execution uses no recorded workspace. JAX
transformations of Warp-backed models retain the analytical/JAX reference route.

After changing physical arrays, call `parameters.validate()` or `batch.validate()`
outside the Tape. Physical-domain checks run on the device and return only compact
error flags. For untaped integration, `batch.refresh()` validates and recomputes
operands directly in persistent buffers. Their addresses remain stable when leaves
are edited or replaced, so existing forward graphs see refreshed values. Use
`batch.prepare()` inside the Tape for independently retained differentiable outputs.
When a recorded query also needs refreshed forward operands, use
`retained, forward = batch.prepare_and_refresh()` inside the Tape. It validates
the leaves, prepares them once, and copies the derived values into the stable
forward buffers.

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
