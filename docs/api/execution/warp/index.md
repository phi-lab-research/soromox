# Warp Integration

Use [system methods](../../../user-guide/execution-devices-and-backends.md)
for ordinary SoRoMoX simulations. If your simulation already uses Warp arrays,
`WarpEvaluator` prepares dynamics and kinematics for `PlanarPCS`, `PCS` and `GVS`.

## Evaluate a rod

Pass the full configuration `q` and generalized velocity `v` as contiguous FP64
Warp arrays on the same device. For a single rod their shapes are
`(1, model.num_coordinates)` and `(1, model.num_velocities)`. Each row includes
any floating base, followed by the internal coordinates or velocities. A spatial
base contributes seven entries to `q` and six to `v`. A planar base contributes
three to each in angle, x and y order.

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
fixed and floating bases as well as different rod families.

## Capture a CUDA graph

Before capturing a CUDA graph, run the prepared operation once with the same
input and output arrays and keep it alive throughout replay.

## Differentiate an evaluation

Use the same `dynamics` and `kinematics` operations from [Evaluate a rod](#evaluate-a-rod).
Both modes support fixed and floating bases. For kinematics, specify fixed
`material_points` when preparing the operation.

### Follow a change in the state

Use forward mode to see how a change in `q` or `v` affects several outputs.
Pass directions `dq` and `dv` with the same shapes and device as `q` and `v`.
Each call returns the values and their directional derivatives.

```python
terms, dterms = dynamics.jvp(q, v, dq, dv)
samples, dsamples = kinematics.jvp(q, dq)
```

By default, `dynamics.jvp` returns the mass matrix, velocity bias and
gravity with their derivatives. If you only need bias and gravity, pass
`include_inertia=False` to skip both inertia arrays.

For kinematics, `dsamples.poses` gives the change in the base and tip poses. Prepare
kinematics with the default `outputs="both"` and call `jvp` outside a tape.

### Compute a loss gradient

Use reverse mode to differentiate a scalar loss with respect to many inputs.
For a loss on the sampled poses, create `q` with `requires_grad=True` and
supply the derivative of the loss with respect to `samples.poses` as
`pose_seed`. Keep the inputs fixed until the backward pass finishes.

```python
import warp as wp

with wp.Tape() as tape:
    terms = dynamics.record(q, v, retain_kinematics=True)
    samples = kinematics.record_from(terms)

tape.backward(grads={samples.poses: pose_seed})
q_grad = q.grad
```

For a loss on dynamics alone, call `dynamics.record(q, v)` and seed the
relevant terms directly. Set `requires_grad=True` on `v` as well if you
need its gradient. If the loss depends only on bias or gravity, use
`dynamics.record(q, v, include_inertia=False)` for a batch that shares one
model. This option requires `retain_kinematics=False`.

### Batch dynamics directions

For `E` states that share a model, prepare a callable with the number of
directions per state. With four directions, each seed array has `4 * E` rows
grouped by state. For repeated JVPs, update input arrays in place to reuse
their bindings. Passing replacement arrays also works. The forward calls
reuse their outputs, so copy any results you need before the next call.

```python
push = dynamics.prepare_jvp(directions=4, include_inertia=False)
terms, dterms = push(q, v, dq_batch, dv_batch)

pull = dynamics.prepare_vjp(directions=4)
q_grad, v_grad = pull(q, v, bias=bias_seeds, gravity=gravity_seeds)
```

Here `push` returns bias and gravity per direction. The reverse call returns
fresh gradients. Pass an `inertia` seed to include the mass matrix in the
reverse calculation. Use separate callables for concurrent evaluations.
Before CUDA capture, run the reverse call once with each combination of seeds.

### Differentiate products and solves

When you need the product `M x`, you can skip forming the matrix derivative.
Supply `x` per state and optionally `dx` per direction.

```python
apply = dynamics.prepare_inertia_action_jvp(directions=4)
Mx, dMx = apply(q, x, dq_batch, dx_batch)
```

The derivative is `(dM) x + M dx`. Omit `dx_batch` to hold `x` fixed.
For kinetic energy, use the velocity as the vector.

```python
energy = dynamics.prepare_kinetic_energy_jvp(directions=4)
T, dT = energy(q, v, dq_batch, dv_batch)
```

To solve for acceleration, supply actuation plus external force minus passive
force as `force`, and its total derivative as `dforce`. The mass matrix must
be positive definite.

```python
solve = dynamics.prepare_acceleration_jvp(directions=4)
a, da = solve(q, v, dq_batch, dv_batch, applied_force=force, d_applied_force=dforce)

inverse = dynamics.prepare_inverse_dynamics_jvp(directions=4)
force, dforce = inverse(q, v, dq_batch, dv_batch, acceleration=a, d_acceleration=da)
```

Both calls include bias and gravity. The inverse call returns `M a + bias + gravity`.
Supply `passive_force` and `d_passive_force` to include passive effort as in
`model.inverse_dynamics`. Products, energies, accelerations and forces have
one value per state and one derivative per direction.

## Vary geometry and material

Use `RodDesignParameters` with PlanarPCS, PCS and GVS. The model supplies
the initial lengths, densities, section dimensions and any explicit inertias.
Supply the material constants in SI units, either as scalars or per segment.
They replace the link material response. Joint properties stay fixed.

```python
import warp as wp
from soromox.execution.warp import RodDesignParameters

design = RodDesignParameters(
    model, young_modulus=2.5e5, shear_modulus=9e4,
    material_damping=0.02, device=q.device,
)
physical = design.refresh()
dynamics.launch(q, v, terms, parameters=physical)
kinematics.launch(q, samples, parameters=physical)

# A unit relative change in density with the state held fixed.
direction = design.prepare_jvp(density=design.density)
terms, dterms = dynamics.jvp(
    q, v, wp.zeros_like(q), wp.zeros_like(v), parameters=direction
)
```

After editing a physical array, `refresh()` validates the design and updates
its reusable buffers. For kinematics, choose fixed `material_points`. Each
point follows its original segment at the same fraction of its length.

For a loss gradient, prepare the design inside the tape. Use
`design.validate()` outside the tape after edits. With a floating base,
`q_internal` contains only the joint and strain coordinates.

```python
material = rod.prepare_material_response()
with wp.Tape() as tape:
    physical = design.prepare()
    terms = dynamics.record(q, v, parameters=physical, retain_kinematics=True)
    samples = kinematics.record_from(terms)
    energy, force, damping = material.evaluate(q_internal, parameters=physical)

tape.backward(grads={energy: wp.ones_like(energy)})
length_grad = design.length.grad
```

### Independent designs and directions

A single prepared design applies to every world. For independent designs,
supply one object per world to `RodDesignParametersBatch`. Repeating an
object accumulates gradients into the same physical arrays.

```python
from soromox.execution.warp import RodDesignParametersBatch

batch = RodDesignParametersBatch([first, second])
directions = batch.prepare_jvp([
    [{"length": d.length}, {"density": d.density}]
    for d in (first, second)
])
rods = WarpEvaluator(model, batch_size=2, device=q.device)
push = rods.prepare_dynamics_terms().prepare_jvp(directions=2)
terms, dterms = push(q, v, dq_batch, dv_batch, parameters=directions)
```

Here `q` and `v` have two rows. The four seed and result rows are ordered
by world, then direction. Each seed dictionary contains FP64 arrays with
the shapes of the corresponding physical inputs. Omitted entries have zero
derivative. For a single design, pass the list of dictionaries to
`design.prepare_jvp(directions=...)`.

Use the same physical directions for `kinematics.jvp` and
`material.jvp(q_internal, dq_internal, parameters=directions)`. With
`WarpEvaluator.from_models`, pass a separate state and seed array for
each model in the same order as its design.

## API reference

::: soromox.execution.warp.evaluator
    options:
      show_root_heading: false
      heading_level: 3
      members: [WarpEvaluator, DynamicsEvaluator, KinematicsEvaluator, DynamicsTerms, Kinematics]

::: soromox.execution.warp.design.parameters
    options:
      show_root_heading: false
      heading_level: 3
      members: [RodDesignParameters, RodDesignParametersBatch, PreparedRodParameters]

::: soromox.execution.warp.design.material.MaterialEvaluator
    options:
      heading_level: 3
      show_root_full_path: false
