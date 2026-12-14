# Warp Integration

Use [system methods](../../../user-guide/execution-devices-and-backends.md)
for ordinary SoRoMoX simulations. If your simulation already uses Warp arrays,
`WarpEvaluator` prepares dynamics and kinematics for `PlanarPCS`, `PCS` and `GVS`.

## Evaluate a rod

Pass the full configuration `q` and generalized velocity `v` as contiguous FP64
Warp arrays on the same device. For a single rod their shapes are
`(1, model.num_coordinates)` and `(1, model.num_velocities)`. Each row includes
any floating base, followed by the internal coordinates or velocities. A spatial
base contributes seven entries to `q` and six to `v`.

```python
from soromox.execution.warp import WarpEvaluator

rod = WarpEvaluator(model, device=q.device)
dynamics = rod.prepare_dynamics_terms()
kinematics = rod.prepare_kinematics(material_points=[0.0, float(model.length)])
terms = dynamics.allocate_outputs()
samples = kinematics.allocate_outputs()

# Repeat these calls after updating the state.
dynamics.launch(q, v, outputs=terms)
kinematics.launch(q, outputs=samples)
```

The first call writes `terms.inertia`, `terms.bias` and `terms.gravity`.
The second writes the base and tip poses and their inertial Jacobians.
Specify material points in meters along the reference rod. For distances
that change at each step, prepare with `num_samples` and pass `s=` to
`kinematics.launch`.

## Evaluate multiple rods

For rods that share a model, set `batch_size` to the number of rows in each
input array. For different models, use `WarpEvaluator.from_models(models)`
and pass `q` and `v` as sequences of single-row arrays in model order. Each
rod uses its own `num_coordinates` and `num_velocities`, so a batch can mix
fixed and floating bases. Group PCS and GVS models separately.

## Capture a CUDA graph

Before capturing a CUDA graph, run the prepared operation once with the same
input and output arrays and keep it alive throughout replay.

## Differentiate an evaluation

For `PlanarPCS`, `PCS` and `GVS`, one `wp.Tape` can differentiate inertia,
velocity bias, gravity, poses and inertial Jacobians with respect to `q` and `v`.
Use `material_points` for recording. Runtime distances supplied with `s=`
are available only through `launch`.

To differentiate a tip pose, prepare both operations on the same evaluator.
Set `requires_grad=True` on the inputs you want to differentiate and keep
their values fixed until the backward pass finishes.

```python
import warp as wp
from soromox.execution.warp import WarpEvaluator

rod = WarpEvaluator(model, device=q.device)
dynamics = rod.prepare_dynamics_terms()
tip = rod.prepare_kinematics(material_points=[float(model.length)], outputs="pose")

with wp.Tape() as tape:
    terms = dynamics.record(q, v, retain_kinematics=True)
    samples = tip.record_from(terms)

tape.backward(grads={samples.poses: pose_seed})
```

Here `pose_seed` is the derivative of the loss with respect to `samples.poses`.
For a loss on dynamics alone, call `dynamics.record(q, v)`
and seed the relevant dynamics terms directly.

Each recording retains its own intermediate values. Use `launch` outside
the tape when you only need the forward result. The recorded PCS operations
use a constant strain basis in the same spatial recursion as GVS.
[Physical parameter recording](gvs.md#native-recorded-differentiation)
is available for GVS.

For derivatives through system methods, use
[JAX transformations](../../../user-guide/differentiation.md).

## Recording implementation

The model adapters in `warp.pcs.recorded` and `warp.gvs.recorded` prepare the
rod geometry, strain basis and material samples. PCS represents each active
strain with a constant basis on the original quadrature grid. PlanarPCS also
maps its base state into spatial coordinates and projects the results back
onto planar coordinates.

`warp.recording` owns the dynamics and kinematics schedules for all three
models. It retains the node history for the reverse pass and for sampling
on the same tape. The spatial cell operations, sample calculations and
operand layouts live in `warp.common`. Both forward and recorded kernels
use these operations. Model adapters can depend on these shared modules
without importing another model family.

## API reference

::: soromox.execution.warp.evaluator
    options:
      show_root_heading: false
      heading_level: 3
      members: [WarpEvaluator, DynamicsEvaluator, KinematicsEvaluator, DynamicsTerms, Kinematics]
