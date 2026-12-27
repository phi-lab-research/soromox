# Warp Integration

Use `WarpEvaluator` to evaluate PlanarPCS, PCS and GVS directly on Warp
arrays. For simulations with the usual SoRoMoX interface, see
[execution devices and backends](../../../user-guide/execution-devices-and-backends.md).

## Evaluate a rod

Create each operation once. Pass configuration `q` and velocity `v` as
contiguous FP64 Warp arrays on the same device, with one row per world.
Include any floating base in the state.

```python
from soromox.execution.warp import WarpEvaluator

rod = WarpEvaluator(model, device=q.device)
dynamics = rod.dynamics()
kinematics = rod.kinematics(material_points=[0.0, float(model.length)])

terms = dynamics.evaluate(q, v)
samples = kinematics.evaluate(q)
```

`terms` contains inertia, velocity bias and gravity. `samples` contains the
base and tip poses and their inertial Jacobians. For repeated evaluations
outside a tape, pass `outputs=terms` or `outputs=samples` to reuse storage.

## Vary geometry and material

Bind a design to the evaluator to use the same physical inputs across
operations. Each evaluation reads the current arrays. Material points are
reference distances in meters and follow their segment as lengths change.

```python
from soromox.execution.warp import RodDesignParameters

design = RodDesignParameters(
    model, young_modulus=2.5e5, shear_modulus=9e4,
    material_damping=0.02, device=q.device,
)
rod = WarpEvaluator(model, device=q.device, design_parameters=design)
dynamics = rod.dynamics()
kinematics = rod.kinematics(material_points=[0.0, float(model.length)])
material = rod.material_response()
design.density.fill_(1050.0)
terms = dynamics.evaluate(q, v)
energy, force, damping = material.evaluate(q_internal)
```

Pass only internal coordinates to the material response. Link properties
can be scalars or per segment. Joint properties stay fixed.

## Differentiate an evaluation

### Follow a change in state or design

Use a Jacobian-vector product (JVP) to find the effect of a specific change.
Call `jvp` outside a tape and prefix each input name with `d` for its
direction. Omitted directions are zero.

For example, to increase every segment’s density by 1% at fixed state,
pass the density change through `dparameters`.

```python
import warp as wp

drho = wp.full_like(design.density, 10.5)
terms, dterms = dynamics.jvp(q, v, dparameters={"density": drho})
```

`dterms.inertia` gives the combined effect on the mass matrix. Add `dq` and
`dv` to vary the state in the same call. Use `include_inertia=False` for
bias and gravity alone.

```python
terms, dterms = dynamics.jvp(q, v, dq=dq, dv=dv, dparameters={"density": drho})
samples, dsamples = kinematics.jvp(q, dq=dq)
response, dresponse = material.jvp(q_internal, dq=dq_internal)
```

For kinematics, use fixed material points and the default pose and Jacobian
outputs. The material response JVP includes forces that depend on strain.

### Differentiate each segment’s material properties

To see how each segment contributes separately, compute the full material
Jacobian at fixed state and geometry. The first block gives one mass matrix
derivative per segment with respect to its density.

```python
material_jacobian = dynamics.prepare_material_jacobian()
values, derivatives = material_jacobian(q, v)
dM_drho = derivatives.inertia[:, :design.segments]
```

Both results contain inertia, bias, gravity and the constant internal
stiffness and damping matrices. For `S` segments, the derivatives have
`4 * S` columns after the world axis. Each block follows segment order,
first for density, then Young’s modulus, shear modulus and material damping.

### Differentiate a loss

For state gradients, call `dynamics.vjp(q, v, gravity=gravity_seed)` or
reuse `dynamics.prepare_vjp()`. Use a Warp tape for design gradients or
a loss involving several operations. Enable gradients on the state inputs
you want to differentiate. Evaluation records automatically on the tape.

```python
with wp.Tape() as tape:
    terms = dynamics.evaluate(q, v)

tape.backward(grads={terms.gravity: gravity_seed})
q_grad, length_grad = q.grad, design.length.grad
```

## Differentiate products and solves

When you need the product `M x`, you can skip forming the matrix derivative.
Supply `x` per state and optionally `dx` per direction.

```python
apply = dynamics.prepare_inertia_action_jvp()
Mx, dMx = apply(q, x, dq=dq, dx=dx)
```

The derivative is `(dM) x + M dx`. Omit `dx` to hold `x` fixed.
For kinetic energy, use the velocity as the vector.

```python
energy = dynamics.prepare_kinetic_energy_jvp()
T, dT = energy(q, v, dq=dq, dv=dv)
```

To solve for acceleration, supply actuation plus external force minus passive
force as `force`, and its total derivative as `dforce`. The mass matrix must
be positive definite.

```python
solve = dynamics.prepare_acceleration_jvp()
a, da = solve(q, v, dq=dq, dv=dv, applied_force=force, dapplied_force=dforce)

inverse = dynamics.prepare_inverse_dynamics_jvp()
force, dforce = inverse(q, v, a, dq=dq, dv=dv, da=da)
```

Both calls include bias and gravity. The inverse dynamics JVP returns the
inertial effort `M a + bias + gravity` and its directional derivative. To
match `model.inverse_dynamics`, supply the passive effort as `passive_force`
and its derivative as `dpassive_force`. Each omitted term contributes zero.
Products, energies, accelerations and forces have one value per state and
one derivative per direction.

The inverse dynamics and acceleration JVPs use Warp Jets by default. For a
fixed strain basis and fixed physical parameters, pass
`derivative_method="analytical"` to `prepare_inverse_dynamics_jvp` or
`prepare_acceleration_jvp` on an evaluator without a bound design.
This works with fixed and floating bases. For a floating spatial base,
include all four quaternion components in `dq`.

For PlanarPCS and spatial PCS, strain is constant along each segment. The
analytical JVP evaluates each quadrature point directly from the motion at
the segment entrance. Only the segment tips propagate motion to the next
segment. GVS integrates strain in order through the cells of each segment.
Both approaches share the state calculations across all requested directions.

Reuse a single `WarpEvaluator` for operations on the same PCS model. It
prepares the point arrays once and shares compatible data across forward
dynamics, analytical JVPs, Jets and reverse mode. Each prepared operation
owns its output buffers and workspace. Prepare separate operations for
concurrent calls.

### Integrate a planar GVS strain field

For a planar rod described by sampled strains, use `PlanarCellOperands` with
`prepare_inertial_force_and_jvp` directly. This low-level operation evaluates
the inertial force, including gravity, and its analytical JVP. The input is an
ordered grid of cells, independent of a high-level rod model.

At the two Gauss nodes of each cell, supply the reference strain and a fixed
basis for the internal coordinates. The nodes are at fractions
`0.5 ± sqrt(3)/6` of the cell length. Strains use angular, x, y order. Store
each quadrature weight in the inertia at the cell exit. Use a zero inertia
for an interval that only transports motion.

This example places a 2 kg mass at the end of a one metre rod with a single
extension coordinate. The two cells share that coordinate.

```python
import numpy as np
import warp as wp

from soromox.execution.warp.rod.inverse_dynamics import prepare_inertial_force_and_jvp
from soromox.execution.warp.rod.operands import PlanarCellOperands

device = wp.get_device("cpu")
strain = np.tile([0.0, 1.0, 0.0], (2, 2, 1))
cells = PlanarCellOperands(
    num_velocities=1,
    floating=False,
    lengths=wp.array([0.4, 0.6], dtype=wp.float64, device=device),
    reference=wp.array(strain, dtype=wp.vec3d, device=device),
    basis=wp.array(strain[:, :, None, :], dtype=wp.vec3d, device=device),
    weighted_inertias=wp.array(
        [[0.0, 0.0, 0.0], [0.01, 2.0, 2.0]], dtype=wp.float64, device=device
    ),
    gravity=wp.zeros(1, dtype=wp.vec3d, device=device),
)
launch = prepare_inertial_force_and_jvp(cells, batch_size=1, device=device)
q = wp.zeros((1, 1), dtype=wp.float64, device=device)
a = wp.full_like(q, 2.0)
da = wp.full_like(q, 3.0)
force, dforce = wp.empty_like(q), wp.empty_like(q)
launch(q, q, a, q, q, da, (force, dforce))
np.testing.assert_allclose(force.numpy(), [[4.0]])
np.testing.assert_allclose(dforce.numpy(), [[6.0]])
```

For a floating base, prepend the angle and world x and y position to each
configuration and include those three slots in the velocities, accelerations
and seed arrays. The basis still contains only internal columns. Supply
gravity in world axes for a floating base and in mount axes for a fixed base.
The basis, lengths and inertias stay fixed during differentiation.


## Batch worlds and directions

Pass a single design to share it across worlds, or one design per world.
A tape sums gradients for shared designs. For different models, use
`WarpEvaluator.from_models(models, design_parameters=designs)` with one
state array per model.

For `E` worlds and `D` directions, group the `E * D` seed rows by world.
For independent designs, each direction maps design objects to fields.
Here two worlds each have a length and a density direction.

```python
rods = WarpEvaluator(model, batch_size=2, device=q.device, design_parameters=[first, second])
push = rods.dynamics().prepare_jvp(directions=2)
dparameters = [
    {d: {"length": d.length} for d in (first, second)},
    {d: {"density": d.density} for d in (first, second)},
]
terms, dterms = push(q_batch, v_batch, dparameters=dparameters)
```

Use `directions=` for the number of directions and `dparameters=` for
their seeds. A material Jacobian always gives one set of columns per
world, even when several worlds share a design.

## Reuse prepared calls

Prepared JVPs and material Jacobians overwrite their outputs on each call.
Copy values you need to keep. An acceleration JVP rejects inputs that overlap
its output buffers. For example, use `wp.clone(a)` to pass the previous
acceleration as `dv`. Prepare one callable per concurrent evaluation.

To share the same physical inputs across operations, prepare the design once.
Pass the resulting operands through `parameters=` on each operation.

```python
push_design = design.prepare_jvp()
parameters = push_design(dparameters={"density": drho})
terms, dterms = dynamics.jvp(q, v, parameters=parameters)
```

Use `design.prepare_evaluation()` for ordinary values. For CUDA graph
capture, warm up the operations with the arrays used for replay and
prepare physical operands outside capture. Evaluate full material
Jacobians outside capture.

## API reference

::: soromox.execution.warp.evaluator
    options:
      show_root_heading: false
      heading_level: 3
      members: [WarpEvaluator, DynamicsEvaluator, KinematicsEvaluator]

::: soromox.execution.warp.outputs
    options:
      show_root_heading: false
      heading_level: 3
      members: [DynamicsTerms, Kinematics, MaterialOperators]

::: soromox.execution.warp.design.parameters
    options:
      show_root_heading: false
      heading_level: 3
      members: [RodDesignParameters, RodDesignParametersBatch, PreparedRodParameters]

::: soromox.execution.warp.design.material.MaterialResponseEvaluator
    options:
      heading_level: 3
      show_root_full_path: false
