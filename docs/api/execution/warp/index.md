# Warp Integration

Use [system methods](../../../user-guide/execution-devices-and-backends.md)
for ordinary SoRoMoX simulations. If your simulation already uses Warp arrays,
`WarpEvaluator` prepares dynamics and kinematics for `PlanarPCS`, `PCS` and `GVS`.

## Evaluate a rod

Pass the configuration and velocity as contiguous FP64 Warp arrays on the
same device. For one rod, `joint_q` and `joint_qd` each have one row, including
any floating base coordinates or velocities.

```python
from soromox.execution.warp import WarpEvaluator

rod = WarpEvaluator(model, device=joint_q.device)
dynamics = rod.prepare_dynamics_terms()
kinematics = rod.prepare_kinematics(material_points=[0.0, float(model.length)])
terms = dynamics.allocate_outputs()
samples = kinematics.allocate_outputs()

# Repeat these calls after updating the state.
dynamics.launch(joint_q, joint_qd, outputs=terms)
kinematics.launch(joint_q, outputs=samples)
```

The first call writes `terms.inertia`, `terms.bias` and `terms.gravity`.
The second writes the base and tip poses and their inertial Jacobians.
Specify material points in meters along the reference rod. For distances
that change at each step, prepare with `num_samples` and pass `s=` to
`kinematics.launch`.

## Evaluate multiple rods

For rods that share a model, set `batch_size` to the number of rows in each
input array. For different models, use `WarpEvaluator.from_models(models)`
with one array per rod in model order. Group PCS and GVS models separately.

A GVS batch can mix fixed and floating bases, different segment counts, and
fixed or configuration-dependent strain parameterizations. The first forward
launch binds the batch to a shared sequence of kernels. Update inputs in place
and reuse outputs to avoid rebuilding these bindings. Before capturing a CUDA
graph, warm up with the same input and output arrays and keep the operation
alive through replay.

## Differentiate an evaluation

Use [JAX transformations](../../../user-guide/differentiation.md) on the
system methods for derivatives of PlanarPCS, PCS and GVS dynamics and
kinematics. For [GVS](gvs.md#native-recorded-differentiation), you can also
record dynamics and sample fixed material points inside a `wp.Tape`.
The [PCS](pcs.md) Warp kernels provide explicit kinematic Jacobian products.
Check `supports_recording` on the prepared operation before recording it.

## API reference

::: soromox.execution.warp.evaluator
    options:
      show_root_heading: false
      heading_level: 3
      members: [WarpEvaluator, DynamicsEvaluator, KinematicsEvaluator, DynamicsTerms, Kinematics]
