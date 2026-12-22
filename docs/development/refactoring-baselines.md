# Refactoring baselines for 0.9.0

[P01 of the refactoring plan](https://github.com/phi-lab-research/soromox/issues/325)
establishes inputs and checks for the public API. Target `release/0.9.0` with
the implementation PRs. The first end to end milestone is P15.

## Run the physical checks

From a clean checkout with Python 3.12, run

```bash
uv run --locked --extra test python -m pytest -q tests/cases tests/test_installation.py tests/test_package_metadata.py
```

`tests/cases/mechanisms.py` holds immutable inputs in SI units.
`inputs.py` defines the row order, the reference configurations and random
directions. Use seed 325 and generate NumPy values once before casting to
each backend's dtype. Keep the fixtures free of device imports. Each test
allocates its own mutable inputs, state and outputs.

`references.py` supplies the formulas. The tests check them independently
using quadrature, moment balance, the parallel axis theorem, convolution,
finite differences and direct tangent integration. The formulas provide the
reference values for future backend tests. Derive expectations from the
physical inputs at test precision.

| Case | Inputs and checks | Implementation coverage |
|---|---|---|
| Fixed flexor | `Flexor`, rectangular section with height along y, tendon at +3 mm and a 20 ms filter. Check section properties, a 50 g payload at 75 mm, gravity moment and filter response. | P09–P15 add pose, acceleration, rollouts and derivatives. |
| Floating rod | Use the same flexor with a free root. Apply a uniform translation and rigid rotation. | P16 checks the 7/6 root widths, sign equivalent quaternions, transported twists and zero internal work from rigid motion. |
| Hollow sections | Concentric circular and elliptical annuli with both inner radii half their outer values. | P17–P21 check area and moments, rotated axes, positive wall thickness, stiffness and gradients. |
| Mixed rod | `MixedRod` and `MIXED_Q`. Two proximal cells, a revolute elbow and a linear Legendre field. Repeat with identity mounts. | P17–P20 check the unwrapped heading, translation, joint offsets and coupled inertia. Check rigid and constant strain limits separately. |
| Pendulum | One hinge, center of mass distance d, rest angle zero measured from downward vertical. | P21 checks gravity torque `−mgd sin(q)`, inertia `I_com + md²`, restoring torque, damping sign and energy balance. |
| Compliant arm | `Arm` at rest with one N·m about the shoulder and two forearm masses. Hold the central inertia fixed. | P09–P15 check the mass matrix, both accelerations, mass derivatives and a directional derivative. P29 adds tracking. |
| UMArm | Twelve coordinates and 24 pressure channels in measured order. | P28–P30 check chamber volumes, antagonistic allocation, pressure limits, lag, reset and closed loop tracking. |
| Heterogeneous rods | `FIVE_WORLDS` expands shared and varying inputs into five independent rows of widths 1, 2, 1, 2, 1. | P08 verifies packing. P22–P24 compare separate solves, permuted worlds, masked resets, shared gradients and graph replay. |

### Comparison rules

Require finite values, exact shapes, indices, ordering and counts. Use
`abs(error) ≤ atol + rtol × abs(reference)` elementwise. Start with the
following limits for these fixtures. Document changes by quantity and scale.

| Quantity | FP64 (atol, rtol) | FP32 (atol, rtol) |
|---|---|---|
| Section area in m² and second moments in m⁴ | 1e−22, 1e−11 | 1e−16, 2e−5 |
| Tip position in m and heading in rad | 2e−10, 1e−11 | 2e−6, 2e−5 |
| Instantaneous loads, accelerations and exact filter response | 1e−12, 1e−11 | 2e−6, 5e−5 |
| Smooth sensitivity against central differences | 1e−12, 1e−7 | 1e−5, 2e−3 |

Use an FP64 reference for both precisions. Compare analytic derivatives
against an independent formula when available. Sweep perturbations to
distinguish truncation from roundoff. For trajectories match the time grid,
refine the step and report convergence for each state separately. For a
failure record case, world, seed, field, precision, maximum error and
backend. Use physical identities and current implementations for comparisons.

## Operation and import inventory

The table tracks migration responsibilities. Update it when moving an
operation or retiring a public name. During P01 install `legacy` for the
existing system classes and `legacy,warp` for the existing Warp evaluator.

| Entry points used by callers | Operations to cover | Owner in the plan |
|---|---|---|
| `soromox`, `systems`, `systems.components` | PCS, PlanarPCS, GVS, pendulum, articulated and preset constructors, material and section laws, root pose, parameter replacement, precomputation | P02–P05, P16–P21 |
| `SoftRobot` configuration and state helpers | Pack, split, normalize, retract, project, configuration rates, base transforms and independent q/v widths | P05–P08, P16 |
| `forward_kinematics*`, `jacobian*`, `integration_kinematics` | Tips, interior samples, batched abscissas, body and world frames, arc length and time derivatives | P09–P10, P16–P21 |
| `dynamics_terms`, `forward_dynamics*`, `inverse_dynamics` | Inertia and solves, Coriolis terms, gravity, stiffness, damping, elastic and passive loads, energies, state and input derivatives | P09–P13, P17–P21 |
| `actuation` and system actuator helpers | Coordinate maps, rates, force projection, efforts, passive elements, parameter changes, threadlike routing, friction and pressure drives | P04, P11, P25–P28 |
| `DynamicalSystem.rollout_to`, `rollout_closed_loop_to`, `rollout_discrete_closed_loop_to`, `simulation.SemiImplicitEuler` | Open loop, continuous and sampled feedback, time stepping, save times and continuation | P12, P14, P30 |
| `control` and `coordinate_transformations` | PID, feedforward, computed torque and impedance controllers, operational and actuation space terms, reference trajectories | P29–P30 |
| `autodiff`, `utils` and `execution` | Custom JVP settings, numerical Jacobians, finite checks, Lie operations, backend selection, solver configuration and transformed queries | P06–P15, P19–P23 |
| `rendering`, examples and design optimization | Poses, sampled sections, tendon geometry, trajectories, diagnostics and differentiable updates | P25–P30, P34 |

### Downstream Warp imports

Before moving a module, exercise the corresponding consumer operation with
the candidate wheel. N01 establishes the boundary, P18 expands it, and
N02–N03 cover scene integration. Keep dependencies directed from the
adapter to SoRoMoX.

| Import surface | Required replacement behavior |
|---|---|
| `execution.warp.WarpEvaluator`, `DynamicsTerms` and rod design parameters | Model packing, buffer ownership, parameter refresh, prepared kinematics, material response, dynamics terms and derivatives |
| `execution.warp.gvs`, its operand, packed, cell and directional kinematics modules | Native shapes, sample and workspace layouts, node motion, directional products, output order and precision |
| `execution.warp.rod` strain, cell and sample modules | Strain columns, cell terms, segment starts and material point sampling |
| `execution.warp.common` joint, floating kinematics and recorded operations | Root and joint transforms, recorded storage lifetime, replay, adjoints and graph capture |
| `execution.warp.actuation`, GVS threadlike operands, `actuation.IdentityActuator` and section properties | Validate the transmission and material law, preserve drive order, compute load once and transfer equal and opposite reactions |

## Performance workloads

Use the [benchmark tools](benchmarking.md) under `tools/benchmarks`. Add
unsupported cases as their operations land. Keep timing reports outside
the correctness tests.

| Driver or workload | Sweep and outputs |
|---|---|
| `benchmark_system_methods.py` | Pendulum, compliant arm and fixed and floating rods with 1, 4 and 16 links. Time tip and interior poses, Jacobians, mass and bias, forward and inverse dynamics, and a full integration step separately. |
| `benchmark_derivatives.py` | Compare one direction, a full linearization and a scalar loss gradient. Vary active state, drive and design inputs. Measure recording, reuse and release separately. |
| `benchmark_model_based_control.py` | Time one feedback evaluation and a full second of tracking. Use 0.1 ms integration, 10 ms holds and 1 ms saves. Check 10,000 steps, 100 commands and 1,001 samples including endpoints. |
| Batched execution and design updates | W = 1, 32, 256 and the largest feasible batch. Include the five worlds and one large outlier, shared and independent parameters, value edits, repeated and novel layouts, capacity overflow, masked resets and first valid step after an edit. |

1. Match hardware, precision, physical inputs, cell count, quadrature, method,
   elapsed simulation time and requested outputs. Validate the outputs before
   timing. Record revision, library and driver versions, device, CPU affinity,
   seed and cache policy. Repeat for JAX and Warp on each supported device.
2. For cold measurements use fresh processes and empty compilation caches.
   Separate model creation, preparation, transfer, compilation or graph
   capture and first synchronized execution where supported. Label a combined
   first call explicitly.
3. For warm measurements reuse buffers and compiled operations. Warm up for
   at least one second. Synchronize before and after each timed operation
   with JAX output readiness or the owning Warp stream. Record at least
   20 samples and report median, p95, throughput, peak workspace, transfers
   and launch count. Report graph replay separately.
4. Repeat with independent processes to estimate run variation. Investigate
   regressions beyond that variation before retiring a specialization. Include
   gradients and complete solves in the decision.
