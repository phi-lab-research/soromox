# Warp Integration

Use the system methods with `backend="auto"` or `backend="warp"` for ordinary
SoRoMoX queries. When an integrator already owns Warp arrays, use
`WarpEvaluator` to prepare native operations for `PlanarPCS`, `PCS` or `GVS`.

## Repeated forward evaluation

Prepare each operation and allocate its outputs once. The model determines
the base type and the planar or spatial kernels. The following example
samples two material points on each of 128 rods sharing the same model.

```python
from soromox.execution.warp import WarpEvaluator

rod = WarpEvaluator(model, device=joint_q.device, batch_size=128)
dyn = rod.prepare_dynamics_terms()
kin = rod.prepare_kinematics(material_points=[0.0, tip_s])
terms = dyn.allocate_outputs()
samples = kin.allocate_outputs()

# Repeat these launches after updating the inputs.
dyn.launch(joint_q, joint_qd, outputs=terms)
kin.launch(joint_q, outputs=samples)
```

Use contiguous FP64 Warp arrays. `joint_q` has shape `(E, Nq)` and
`joint_qd` has shape `(E, Nv)`. Both include any floating base. For a single
rod, omit `batch_size` and pass one row. The outputs keep the leading batch
dimension.

| Field | Shape |
| --- | --- |
| `terms.inertia` | `(E, Nv, Nv)` |
| `terms.bias`, `terms.gravity` | `(E, Nv)` |
| `samples.poses` | `(E, S, 3)` for planar poses or `(E, S, 4, 4)` for spatial transforms |
| `samples.inertial_jacobians` | `(E, S, 3, Nv)` or `(E, S, 6, Nv)` |

For poses or Jacobians alone, pass `outputs="pose"` or `outputs="jacobian"`
to `prepare_kinematics`. The other field is `None`. For distances that change
at each step, prepare with `num_samples=S` instead of `material_points` and
pass an `(E, S)` array in meters as `s=` to `kin.launch`.

Each operation reuses its scratch buffers. Prepare separate operations for
overlapping launches on different streams. Warm up before CUDA graph capture
and keep the operations and arrays alive through replay. Changing values in
place preserves the bindings. Replacing storage requires recapture.

## Different rods in one batch

Use `WarpEvaluator.from_models(models, device=device)` for a sequence of
PCS models or a sequence of GVS models. Supply one configuration and velocity
array per rod, each with a single row. Pass one vector of material points
per rod. The output list follows model order. Forward evaluation launches
each rod separately. GVS recording uses packed launches even for different
base types, sizes or sample counts.

## Gradients and direct kernel access

GVS supports [recording dynamics and material samples](gvs.md#native-recorded-differentiation)
on a Warp tape. Check `supports_recording` on the prepared operation.
PCS uses the forward interface and its existing directional products.

For custom schedules, the [PCS](pcs.md) and [GVS](gvs.md) modules expose
raw kernels, direct launch functions, operand bundles and workspace shapes.

::: soromox.execution.warp.evaluator
    options:
      show_root_heading: false
      show_source: false
      heading_level: 2
      members: [WarpEvaluator, DynamicsEvaluator, KinematicsEvaluator, DynamicsTerms, Kinematics]
      members_order: source
      docstring_section_style: table
