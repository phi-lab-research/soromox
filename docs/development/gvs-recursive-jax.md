# Recursive JAX GVS formulation

The recursive assembly is now the production default for both JAX and Warp.
The measurements below describe the original JAX prototype; see the
[production migration and benchmarks](gvs-recursive-production.md) for the
current public API results and Warp implementation.

This prototype implements the virtual-joint forward/backward dynamics formulation
used by SoRoSim++ in JAX, using the existing SoRoMoX GVS model and Lie operators.
The branch starts at `origin/main` revision
`d82e0814cb0e1c5887499248876092df82039319`.
The reference source was SoRoSim++ `main`
[`57369d09`](https://github.com/GVSRobotics/sorosimpp/tree/57369d09c48a0b5abda3e2300b1a7838aafffc30)
and `anup_dev`
[`2d6f8288`](https://github.com/GVSRobotics/sorosimpp/tree/2d6f82888fa01102b057592b01928489227bd60c),
especially `Rod::buildJoints`, the forward motion pass, and the inverse-dynamics
mass backward pass. This is a JAX implementation of the equations, using shared
SoRoMoX kinematic primitives rather than a binding to the C++ library.

## Use

```python
import jax
from soromox.systems.gvs import recursive

jax.config.update("jax_enable_x64", True)

# robot is an ordinary GVS instance; q/v use its existing conventions.
M, Cv, G = recursive.dynamics_terms(robot, q, v)
required_effort = recursive.inverse_dynamics(robot, q, v, acceleration)
kinematics = recursive.spatial_kinematics(robot, q, v)
y = robot.pack_state(q, v)
ydot = recursive.forward_dynamics(robot, 0.0, y, (u, tau_external))
```

`inverse_dynamics` returns `M @ acceleration + Cv + G`; elasticity, damping,
actuation and external efforts are handled by `forward_dynamics` using the
existing model APIs. The original `robot.dynamics_terms(..., backend="jax")`
and `robot.forward_dynamics` remain the comparison paths. For a custom Diffrax
rollout, use an `ODETerm` whose function calls `recursive.forward_dynamics`.

`dynamics_terms` accepts individual states or a matching leading batch dimension.
All four functions also work with `jax.vmap`, forward and reverse differentiation,
and immutable model updates. A floating base uses the existing quaternion
configuration/world-frame velocity convention, with unequal configuration and
velocity dimensions. `spatial_kinematics` returns world transformation matrices,
body Jacobians, body twists and acceleration bias at the physical joint and every
Magnus cell endpoint of each segment, including its tip. Padding nodes are omitted.

The same path handles all six current strain basis families, all eight joint
families, heterogeneous basis orders and quadrature, rotational basis scaling,
nonzero reference strain, geometry/material updates, full sectional inertia,
COM offsets and tip inertia. It uses the existing serial GVS topology.

## Equations

For a virtual joint, let `X = Ad(exp(Omega)^-1)` and let `Z = dOmega/dq_local`.
The existing fourth-order two-point Magnus formula supplies `Omega` and `Z`.
The local body motion subspace is `S = X T(Omega) Z`. Define local velocity
`r = S v_local` and local acceleration bias
`beta = X (Tdot Z + T Zdot) v_local`. Both are evaluated before the chain sweep;
no global Jacobian time derivative is formed.

The forward recursion is

```text
v_i  = X_i v_parent + r_i
b_i  = X_i b_parent + beta_i + ad(X_i v_parent) r_i
J_i  = X_i J_parent + S_i E_i
G_i  = X_i G_parent
```

`E_i` selects local coordinates from the generalized velocity. Multiple virtual
joints of one rod select the same strain coordinates. For inverse dynamics,
add `S_i acceleration_local` to the acceleration recurrence. Floating-base
initial conditions include the base Jacobian and its moving-frame acceleration
bias; a fixed base starts with zero motion.

With quadrature-weighted spatial inertia `I_i`, form the body contributions

```text
Fmass_i = I_i J_i
Fc_i    = I_i b_i + coad(v_i) I_i v_i
Fg_i    = -I_i G_i
```

Transport their composite columns backward:

```text
W_i = [Fmass_i, Fc_i, Fg_i] + X_child.T W_child
[M, Cv, G] += E_i.T S_i.T W_i
```

This computes `M = d(ID)/d(acceleration)` analytically through the same backward
pass as the forces. It does not invoke automatic differentiation to construct M,
and does not form a full `C` or `J.T I J` at each quadrature point. The separate
inverse-dynamics function omits the global Jacobians and mass derivative columns.
The generalized mass matrix and the forward-dynamics solve remain dense.

## Optimizations

- Evaluate independent physical-joint and Magnus-cell terms with `vmap`.
- Process actual quadrature nodes, skipping heterogeneous padding. Fixed identity
  joints and the final massless tip are also removed from dynamics sweeps.
  Full-inertia models retain their tip samples.
- Transform motion subspaces to the child body frame once, and propagate only
  velocity and acceleration bias instead of a complete Jacobian time derivative.
- Apply diagonal spatial inertia elementwise; retain full spatial matrices for
  the general COM/sectional/tip-inertia case.
- Pack mass derivative, velocity force and gravity into one backward scan.
- Combine projections for all cells sharing rod coordinates in one matrix
  product. This avoids a large per-node generalized matrix and repeated
  scatter-adds into the same rows. Physical joints use only their active columns.
- Keep loops compiled with `lax.scan`. `scan_unroll` is an optional positive
  static tuning argument; the default is 1. Exploratory tests with 4 showed
  mixed improvements and regressions, so it is not enabled by default.

These optimizations apply to variable strain and mixed joints. There is no
constant-strain approximation or automatic fallback to the original assembly.
The forward scan still carries global-width Jacobians, and the backward pass
stores their wrench derivatives. Further optimization may be useful for very
long chains or very large coordinate counts.

## Verification

Run:

```bash
JAX_PLATFORMS=cpu PYTHONPATH=src python -m pytest -q tests/systems/test_gvs_recursive.py
```

Tests compare mass, velocity forces and gravity at zero and nonzero states,
including every joint/basis family, both base types, full inertias and mixed
quadrature counts. They check spatial kinematics, the mass matrix against the
acceleration derivative of value-only inverse dynamics, state JVPs and VJPs,
batching, density gradients, immutable parameter updates, forward dynamics with
actuation/external forces, rigid links, excess padding and scan unrolling.
The baseline and prototype share local Lie operators, so these checks establish
assembly equivalence within SoRoMoX; they are not an independent C++ validation.

## CPU benchmark protocol

```bash
JAX_PLATFORMS=cpu PYTHONPATH=src taskset -c 0 python \
  tools/benchmarks/benchmark_gvs_recursive.py \
  --iterations 300 --repeats 9 \
  --output docs/development/benchmarks/gvs_recursive_cpu_terms.json

JAX_PLATFORMS=cpu PYTHONPATH=src taskset -c 0 python \
  tools/benchmarks/benchmark_gvs_recursive.py \
  --operation forward --cases constant order3 three_links eight_links order6 \
  --iterations 300 --repeats 9 \
  --output docs/development/benchmarks/gvs_recursive_cpu_forward.json
```

Both paths use JAX, CPU, float64, identical models and inputs. Results include
scalar compilation time, benchmark-loop compilation time, median execution time
per evaluation in a compiled serial loop, and synchronous Python-call latency.
Every timed loop changes q and v to prevent loop-invariant hoisting and consumes
all output entries. Timings alternate implementation order across repetitions,
synchronize all outputs, and exclude construction and compilation. The benchmark
asserts numerical agreement before timing each case. Dynamics terms use
entrywise tolerances (relative `1e-8`, absolute `1e-10`). Forward dynamics uses
a relative vector-norm tolerance of `1e-8` and additionally requires the scaled
residual of the dynamics equation to be below `1e-12`, evaluated against the
original assembly for both paths. The condition number and measured residuals
are recorded. This accounts for amplification of roundoff by the dense solve
without discarding the absolute acceleration discrepancies. Source hashes, CPU affinity,
versions, dimensions and all loop timing samples are saved with the results.

The loop measurements approximate repeated evaluation inside a compiled
simulation/control program. Python latency includes dispatch and synchronization.
Forward-dynamics measurements additionally include actuation, passive forces,
damping and the dense inertia solve; they do not include a time integrator.
These are comparisons against the current SoRoMoX implementation, not C++
SoRoSim++ timings. The recorded comparison uses one core on the measured CPU;
results do not establish a universal optimum across CPUs, threading or batching.

## Measured CPU results

Intel Core Ultra 9 285K, CPU core 0, JAX 0.11.0, Python 3.12.13, float64.
Each value is the median of nine runs of 300 changing-state evaluations inside
a compiled loop. Lower microseconds are better.

| Dynamics assembly case | Velocity DOFs | Current (µs) | Recursive (µs) | Speedup |
|---|---:|---:|---:|---:|
| One link, constant strain | 6 | 19.39 | 11.44 | 1.70× |
| One link, order 3 | 24 | 29.75 | 18.68 | 1.59× |
| One link, 20 quadrature points | 18 | 64.33 | 43.20 | 1.49× |
| Three links, order 2 | 54 | 96.30 | 62.33 | 1.55× |
| Eight links, order 1 | 96 | 223.78 | 133.03 | 1.68× |
| Three links, order 6 | 126 | 221.96 | 151.91 | 1.46× |
| Six links, mixed bases/joints | 136 | 365.12 | 242.02 | 1.51× |
| Floating, mixed joints, full inertia | 65 | 135.78 | 97.80 | 1.39× |

| Forward dynamics case | Velocity DOFs | Current (µs) | Recursive (µs) | Speedup |
|---|---:|---:|---:|---:|
| One link, constant strain | 6 | 20.96 | 12.78 | 1.64× |
| One link, order 3 | 24 | 32.60 | 21.33 | 1.53× |
| Three links, order 2 | 54 | 103.84 | 69.75 | 1.49× |
| Eight links, order 1 | 96 | 249.09 | 148.35 | 1.68× |
| Three links, order 6 | 126 | 260.13 | 187.44 | 1.39× |

Assembly improved by 1.39–1.70× and full forward dynamics by
1.39–1.68× on the measured cases. The largest absolute discrepancy
across entries of M, Cv and G in the eight benchmark states was 8.88e-16.

The maximum relative vector-norm discrepancy in the forward state derivative was
2.35e-10. The largest absolute component discrepancy was 1.44e-04;
the mass condition number reached 7.81e+07. Both implementations satisfied
the original dynamics equation with scaled residuals at most 8.74e-17.
The absolute discrepancy reflects roundoff amplification in these ill-conditioned
solves; these pointwise checks do not establish long-horizon trajectory agreement.

Scalar assembly compilation took 1.82–2.77 seconds for the current path and
1.05–2.36 seconds for the recursive path. Synchronous Python-call latency also
improved in every assembly case. The raw
[assembly results](benchmarks/gvs_recursive_cpu_terms.json) and
[forward-dynamics results](benchmarks/gvs_recursive_cpu_forward.json) contain
compile times, all loop timing samples, API latency and numerical diagnostics.
The forward sweep was completed in two processes with identical source hashes
and environment settings after the initial process stopped after three cases.

Validation completed: **10 tests passed** in the prototype test module; Ruff
lint and formatting checks passed for the implementation, tests and benchmark.

For larger systems, memory measurements, and state JVP/VJP performance, see the
[CPU memory and differentiation benchmark](gvs-recursive-ad-cpu.md).

For batched GPU forward dynamics, see the
[RTX 5090 benchmark](gvs-recursive-gpu.md).
