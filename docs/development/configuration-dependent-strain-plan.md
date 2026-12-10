# GVS configuration-dependent strain parameterizations

Status: Stages A–E implemented on `codex/gvs-strain-parameterization-interface`.
Stage F remains planned. Publication benchmarks against `origin/main`, including
native CUDA measurements, are recorded in the [benchmark report](gvs-strain-benchmarks.md).
The subsequent [correctness validation](gvs-correctness-validation.md) adds
independent continuum dynamics references, physical and trajectory checks, and
explicit CPU/CUDA derivative coverage in the shared tests.
Consolidated on 2026-12-09. Breaking API changes are allowed. The design prioritizes
clear parameter ownership, a small user interface, and shared mathematical
contracts across JAX, Warp, and analytical differentiation.

The first milestone is configuration-dependent strain parameterization with no
explicit time dependence. Explicitly time-dependent parameterizations are a later
milestone and must not delay the first release.

## 1. Scope and implementation baseline

The first milestone includes:

- Linear and nonlinear parameterizations through one public interface.
- Segment-local coordinates with a fixed dimension during simulation.
- Mixed parameterization families and coordinate counts within one robot.
- Fixed and floating bases, existing joint types, and supported inertia layouts.
- Kinematics, dynamics, material forces, energy, and actuation integration.
- JAX autodiff and composable analytical state derivatives.
- Native Warp evaluation and integration with the recorded Warp autodiff path.
- Parameter derivatives, explicit dynamics Jacobians, and rollout-gradient tests.

Adaptive coordinate counts, coupling a link's strain directly to other segments'
coordinates, and explicitly time-dependent fields are outside this milestone.

The planning baseline is `origin/main` at `d87f35fe`, containing:

- [PR #273](https://github.com/phi-lab-research/soromox/pull/273): shared analytical
  dynamics derivatives, reverse recurrences, and explicit Jacobian assembly.
- [PR #276](https://github.com/phi-lab-research/soromox/pull/276): reusable GVS motion
  preparation and CPU spatial block elimination.

Coordinate the Warp work with
[PR #274](https://github.com/phi-lab-research/soromox/pull/274), which was open when
inspected and provides native recorded autodiff for GVS. These are recorded
planning observations, not assertions about the PRs' status when implementation
begins. Recheck the implementation baseline before starting changes.

### Reference implementations

The mathematical reference is Mathew et al., *Reduced order modeling of hybrid
soft-rigid robots using global, local, and state-dependent strain parameterization*,
particularly Sections 2.2–2.3 and 4.2 and the dependent-basis appendices.
[Paper](https://journals.sagepub.com/doi/10.1177/02783649241262333).

The MATLAB repository at `24d573a3e864ffda87c42ee462a6ed620133cc7b` contains a
separate [SoRoSim_NL_Basis.zip](https://github.com/GVSRobotics/SoRoSim/blob/24d573a3e864ffda87c42ee462a6ed620133cc7b/SoRoSim_NL_Basis.zip).
Its `Custom Dependent (q)` path and callbacks returning
`Bq`, `dBqdq`, and `d2Bqdqdq_qd` are useful references for values, coordinate
Jacobians, and velocity-contracted Hessians. It also includes sigmoid examples.
The archive's `derivatives.m` evaluates the ODE right-hand side; its name does
not establish support for analytical derivatives of that right-hand side.

The newer MATLAB
[SoftJointDifferentialKinematics_Z4.m](https://github.com/GVSRobotics/SoRoSim/blob/24d573a3e864ffda87c42ee462a6ed620133cc7b/Differentiable_SoRoSim/Basic_functions/SoftJointDifferentialKinematics_Z4.m)
still constructs affine strain samples in the inspected revision. Its analytical
formulas therefore require extension for the new feature.

The inspected [sorosimpp strain interface](https://github.com/GVSRobotics/sorosimpp/blob/33be4e9ffa6e0feaaa5c3eb191f9210da0425125/include/sorosimpp/math/StrainBasis.hpp)
and [theory documentation](https://github.com/GVSRobotics/sorosimpp/blob/33be4e9ffa6e0feaaa5c3eb191f9210da0425125/docs/theory.md)
use fixed spatial bases. Its separation of local kinematics and recursive
dynamics is useful architectural inspiration.

These sources were inspected, not executed as numerical validation. Check the
MATLAB expressions independently before using exported results as test fixtures.

## 2. Mathematical and coordinate contracts

Use the package's backbone-coordinate terminology:

| Name | Meaning |
| --- | --- |
| `s` | Global reference backbone abscissa, in metres |
| `s_local` | Reference abscissa measured from the segment start, in metres |
| `s_normalized` | `s_local / length`, in `[0, 1]` |
| `q_link` | Active coordinates of one link's strain parameterization |
| `qd_link` | Rates of those internal coordinates (`dq_link / dt`) |

For a segment with reference length `L`, write

\[
\xi(s_{\mathrm{normalized}},q)
=\xi^\ast(s_{\mathrm{normalized}})+\Psi(s_{\mathrm{normalized}},q),
\qquad G=\partial\Psi/\partial q.
\]

The first milestone retains the existing reference-strain representation; it
does not require a new arbitrary reference-strain function API. The reference
strain remains owned by the physical link and is added once, including when
several parameterizations are composed.

The parameterization returns a six-component physical strain increment in
angular-then-linear order: angular strains have units of inverse length and
linear strains are dimensionless. Coordinate units depend on the
parameterization and must be documented by each built-in family.

There is no explicit time dependence, but the coordinate Jacobian changes along
a trajectory:

\[
\dot G=DG(q)[\dot q],\qquad
\dot\xi=G\dot q,\qquad
\ddot\xi=G\ddot q+\dot G\dot q.
\]

For a field expressed as `Phi(s_normalized, q) @ q`, `G` includes the derivative
of `Phi`. Returning `Phi` alone would produce incorrect velocities and forces.

Body velocity remains `J @ v`, and kinetic energy remains
`0.5 * v.T @ M(q) @ v`. Floating-base configuration rates still use the existing
configuration-to-velocity mapping; full robot `qdot` and generalized `v` must
not be identified when their dimensions or conventions differ.

Sampling converts spatial derivatives using
`d/ds = (1 / L) * d/ds_normalized`. Derivatives with respect to geometry must
also include changes in normalized sample positions and physical quadrature
weights. Public robot sampling methods continue to accept physical `s`.

## 3. Public construction and extension interface

Replace `GVSSegment.basis` and `StrainBasisSpec` with
`GVSSegment.strain_parameterization`. Reserve `strain` for evaluated arrays and
`strain_jacobian` for their coordinate derivatives.

Proposed construction:

```python
segment = GVSSegment(
    joint=JointSpec(type="fixed"),
    link=LinkSpec(
        length=0.8,
        # Cross-section geometry, density, and reference strain...
        material=IsotropicMaterial(
            young_modulus=1e6,
            poisson_ratio=0.45,
            material_damping_coefficient=1e4,
        ),
    ),
    strain_parameterization=SigmoidStrainParameterization(
        components=("kappa_y", "kappa_z"),
    ),
    num_gauss_points=15,
)
robot = GVS.from_segments([segment])
```

The interfaces through Stage E below are implemented; later-stage APIs remain design
proposals. `LinkSpec.material` provides canonical material ownership for GVS.
The stage-specific sections document compatibility and current coverage.

### One executable parameterization object

```python
class StrainParameterization(eqx.Module):
    @property
    def num_coordinates(self) -> int:
        ...

    @property
    def coordinate_names(self) -> tuple[str, ...]:
        ...

    def increment(self, s_normalized: Array, q: Array) -> Array:
        """Return the physical strain increment, shape (6,)."""
        ...
```

The scalar evaluation accepts `q` with shape `(num_coordinates,)`. Numeric
parameters are array attributes and remain differentiable PyTree leaves.
Structural choices are static attributes. Evaluation must be pure, compatible
with JAX transformations, and independent of mutable caches or the full robot.

This object is executable and carries its parameters; it does not need a
second public `Spec` wrapper. Custom users implement the value function and
coordinate metadata. Derivatives are supplied by the library, with optional
optimized implementations described below.

### Built-in parameterizations

| Class | Coordinate interpretation |
| --- | --- |
| `FixedBasisStrainParameterization` | Coefficients of an existing spatial basis family |
| `SigmoidStrainParameterization` | Amplitude, slope, and center for each selected component |
| `GaussianPulseStrainParameterization` | Amplitude, width parameter, and center for each selected component |
| `SumStrainParameterization` | Concatenated coordinate blocks of its constituent parameterizations |

```python
linear = FixedBasisStrainParameterization(
    family="legendre",
    components=("kappa_y", "kappa_z"),
    order=2,
)

combined = SumStrainParameterization(
    FixedBasisStrainParameterization(family="legendre", components=("kappa_y",), order=1),
    SigmoidStrainParameterization(components=("kappa_y",)),
)
```

`SumStrainParameterization` adds increments, concatenates coordinate blocks and Jacobian columns,
and adds the link reference strain only at the sampling boundary. Independent
blocks can still describe redundant deformations, so composition does not
guarantee full coordinate rank.

For the initial nonlinear families, define the sigmoid component as
`amplitude * sigmoid(-slope * (s_normalized - center))` and the Gaussian as
`amplitude * exp(-width**2 * (s_normalized - center)**2)`. Use stable sigmoid
evaluation. Document width and slope domains, equivalent representations, and
rank-deficient configurations. An all-zero coordinate vector is not a generally
valid default initialization for these models.

### Attribute and coordinate ordering

Order construction attributes as `joint`, `link`, `strain_parameterization`,
then `num_gauss_points`: physical chain, coordinate representation, integration.
Prefer keyword construction.

Use a single declared coordinate order throughout the library:

1. Segments follow backbone order.
2. Within a segment, joint coordinates precede link coordinates.
3. Built-in fields follow the supplied `components` order.
4. Sigmoid coordinates are `(amplitude, slope, center)` per component; Gaussian
   coordinates are `(amplitude, width, center)` per component.
5. Linear coordinates follow component order and then the family's documented
   basis-slot order. `SumStrainParameterization` follows constituent order.

For example, the two-component sigmoid reports
`kappa_y.amplitude`, `kappa_y.slope`, `kappa_y.center`,
`kappa_z.amplitude`, `kappa_z.slope`, `kappa_z.center`.
Composition prefixes names with constituent indices to keep them unique.
Derive coordinate offsets and gather/scatter maps from this metadata.

## 4. Canonical parameters and execution layout

Group public parameters by segment rather than maintaining parallel tuples of
parameterizations and physical link data:

```python
class GVSSegmentParams(eqx.Module):
    joint: GVSJointParams
    link: GVSLinkParams
    strain_parameterization: StrainParameterization


class GVSParams(eqx.Module):
    segments: tuple[GVSSegmentParams, ...]
    # Robot-wide base and gravity parameters follow.
```

`GVSLinkParams` owns reference length, density, cross-section parameters,
reference strain, and material. This GVS-specific representation replaces the
use of generalized stiffness/damping matrices as its material description.
Keep shared physical utilities reusable by PCS without forcing this GVS
parameter-layout migration onto PCS in the same change.

The access path is
`robot.params.segments[i].strain_parameterization`. Each parameterization is
stored once, including its static settings and numeric leaves. Physical values,
field parameters, and generalized state coordinates have distinct ownership:
the current `q` and generalized velocities are simulation inputs, not parameter attributes.

`GVSStructure` stores derived execution metadata: segment offsets, active
coordinate widths, padding sizes, quadrature layouts, and compatible evaluation
groups. It does not own a second editable copy of a parameterization.

`with_params` accepts same-structure numeric updates and refreshes derived
physical arrays. Changes to field type, components, composition, coordinate
count, or parameter PyTree structure require reconstruction. Check structure
at the update boundary rather than during every dynamics call.

JAX and Warp consume packed execution views derived from these public parameters.
Preserve JAX tracing through numerical packing and parameter preparation. Native
Warp recordings must preserve the connection from input parameter arrays to
derived operands. Host conversion is permitted for static construction, not as
a shortcut inside a differentiable evaluation.

### Persistent preparation versus evaluation results

| Persistent preparation | Per-evaluation results |
| --- | --- |
| Quadrature nodes, weights, and masks | Strain at current coordinates |
| Coordinate maps and evaluation groups | Coordinate Jacobians and rates |
| Reference strains and physical operators | Magnus and local motion terms |
| Cached basis samples for linear fields | Derivative and reverse-pass intermediates |

Prepared physical arrays are derived data and must be refreshed when their
source parameters change. Configuration-dependent samples live in an evaluation
workspace or a recording, not a mutable cache on the model. Reuse a preparation
within one call where forces and derivatives share it.

For heterogeneous fields, group compatible types and shapes for vectorized
execution. Pass active coordinate slices to the evaluator and introduce padding
at the execution boundary. Do not evaluate nonlinear formulas at artificial
padded coordinates and rely on multiplication by zero to remove invalid values.

## 5. Sampling and local integration interfaces

Provide separate evaluation levels so pose queries do not compute acceleration
derivatives:

```python
class StrainLinearization(NamedTuple):
    strain: Array       # (6,)
    jacobian: Array     # (6, n)


class StrainMotion(NamedTuple):
    strain: Array          # (6,)
    jacobian: Array        # (6, n)
    jacobian_rate: Array   # (6, n), DG(q_link)[qd_link]
```

```python
evaluate_strain(parameterization, reference, s_normalized, q) -> Array
linearize_strain(parameterization, reference, s_normalized, q) -> StrainLinearization
evaluate_strain_motion(parameterization, reference, s_normalized, q_link, qd_link) -> StrainMotion
strain_spatial_derivative(parameterization, s_normalized, q) -> Array
```

The spatial derivative above concerns the increment and normalized coordinate.
The sampling layer adds any supported reference contribution and converts to
physical arc length. Keep spatial differentiation distinct from differentiation
with respect to configuration.

Evaluate the same parameterization at Magnus collocation points, material-force
quadrature points, and arbitrary abscissae. Use one sampling implementation for
kinematics, material forces, tendon routing, and rendering.

Public model queries become `strain(q, s)` and `strain_jacobian(q, s)`, with
`_abscissa_batched` variants following the existing convention. Their scalar
outputs have shapes `(6,)` and `(6, num_coordinates)`. Strain is local to a link;
joint and floating-base columns vanish. Define exact inter-segment boundary
sampling through the existing segment-classification convention, and permit
explicit segment selection where callers need one-sided values.

Retire `strain_and_basis`; use an internal fused strain/linearization evaluator
when both outputs are needed. `G` is a true coordinate Jacobian, not a claim
that the strain field is linear.

### Magnus interface

```python
class MagnusMotion(NamedTuple):
    twist: Array             # (6,)
    jacobian: Array          # (6, n)
    twist_rate: Array        # (6,)
    acceleration_bias: Array # (6,), evaluated at zero coordinate acceleration


def magnus_motion(
    physical_cell_length,
    sample_1: StrainMotion,
    sample_2: StrainMotion,
    qd_link,
) -> MagnusMotion:
    ...
```

Implement value-only and linearization variants alongside this motion evaluator.
The two-point Magnus algebra combines strain values and their derivatives,
including the velocity cross-bracket and the nonlinear strain acceleration.
It has no knowledge of field families or material properties.

Convert the result through the SE(3) exponential and tangent map into local pose,
motion subspace, relative velocity, and acceleration bias. Feed these into the
existing `_Nodes` recurrence and spatial inertia solver. Rigid joints continue
to supply their existing local operators.

Retain optimized linear-field kernels as implementations of the same contract.
Only use a constant-strain specialization when spatial constancy and its
derivative assumptions are established structurally; spatial constancy does
not imply affine dependence on configuration.

## 6. Material response, actuation, and public mechanics queries

Material properties become canonical parameter leaves. Support
`IsotropicMaterial` and `SectionalLinearMaterial`; the latter supplies physical
six-dimensional elastic and viscous operators. Reuse existing cross-section,
shear, and torsion-law utilities to evaluate sectional operators.

For strain increment `Psi`, Jacobian `G`, elastic operator `Sigma`, and viscous
operator `Upsilon`, the resisting efforts are

\[
f_{\mathrm{el}}=\int G^T\Sigma\Psi\,ds,\qquad
f_{\mathrm{damp}}=\int G^T\Upsilon G\dot q\,ds.
\]

Use physical quadrature weights. Maintain the library's resisting/applied force
sign conventions when these terms enter forward and inverse dynamics.

Public mechanics semantics:

- `elastic_force(q)` returns the projected elastic effort.
- `elastic_force_derivative_q(q)` returns its full coordinate derivative,
  including the derivative of `G.T`.
- `damping_matrix(q)` returns the projected viscous matrix.
- Elastic energy is integrated from the sectional material law.
- Kinetic energy and the energy-consistent Coriolis convention remain valid,
  with their dependence on the nonlinear motion map included.

Retire argument-free `stiffness_matrix()` in favor of the elastic-force derivative
query. Explicit generalized stiffness and damping belong to coordinate-space
passive-force components, with an explicit rest configuration and coordinate
selection. They must not be interpreted as sectional constitutive operators.
Do not attempt to reconstruct a unique material law from a projected matrix.

Update `with_isotropic_material` and related construction helpers to update the
canonical material rather than discard it after projection. Material and
geometry updates must refresh derived sectional data.

Distributed actuation uses `G.T` for projection. Tendon path rates remain
`length_jacobian @ v`, but both path derivatives and strain derivatives must use
the general sampling interface. Audit `_affine_strain_quadrature` and all
constant-basis force shortcuts: restrict them to the linear case or replace
them with general derivative actions. Include routing spatial derivatives,
passive routed springs/dampers, and supported friction laws in capability checks.

## 7. Analytical differentiation

The existing motion-subspace implementation assumes an affine or quadratic
integrated twist with a constant Hessian. General nonlinear parameterizations
require extending this local contract, including wrench-projection derivatives.

For built-ins, supply explicit local derivative actions:

```python
strain_motion_jvp(
    parameterization, reference, s_normalized, q_link, qd_link,
    parameterization_direction, reference_direction,
    s_normalized_direction, q_link_direction, qd_link_direction,
) -> tuple[StrainMotion, StrainMotion]
```

The parameterization direction has the corresponding numeric PyTree leaves;
static metadata has no tangent. Include the geometry-to-sampling chain rule
outside this operation. Scalar spatial derivatives and value-only actions must
remain available without computing the full motion result.

Differentiating `jacobian_rate` generally requires third derivatives of the
strain function. Implement contractions directly; do not materialize a dense
third-order tensor for an individual product. Account for both configuration
and coordinate-rate directions when differentiating `DG(q_link)[qd_link]`.

Keep optimized rules outside user classes. Custom parameterizations receive
local JAX autodiff fallbacks. A missing local rule must not route an unsupported
field through the old constant-Hessian formulas. Use explicit capabilities for
each operation and family.

Reuse the shared analytical chain recurrences for:

- Individual JVPs and reverse products.
- Batched direction columns and explicit state/input Jacobians.
- Inverse dynamics, mass actions, and standalone force queries.
- Fixed and floating bases, including the distinction between coordinates and
  generalized velocities.

Transpose analytical local linear actions for pullbacks, with specialized
pullbacks where useful. Preserve the existing global reverse recurrence rather
than assembling a full Jacobian for every VJP. Rules must remain differentiable
under higher-order JAX transformations.

For forward dynamics, reuse the inertia solve and its factors:

\[
M\,\delta a
=\delta f_{\mathrm{applied}}
-\delta f_{\mathrm{required}}\big|_{a\ \mathrm{fixed}}.
\]

The required effort includes inertial, gravitational, and passive terms according
to the selected residual convention. Reuse the CPU spatial solver and the
accelerator solve path; do not introduce an explicit matrix inverse.

Built-in configuration-dependent fields must pass analytical state-derivative
tests. Physical and field-parameter derivatives must remain correct through
the existing component-wise AD fallback where a dedicated analytical rule is
not implemented. Document this coverage rather than describing every parameter
derivative as fully analytical.

## 8. Warp execution and differentiation

Provide native adapters for the same field definitions. Keep Warp imports and
device types in `execution/warp`; public parameterizations must work without
Warp installed. Resolve adapters by supported parameterization type and static
options during preparation. Custom JAX callables require a native adapter for
Warp execution; they cannot execute as Python callbacks inside kernels.

Prepare packed device descriptors for segment coordinate maps, field metadata,
numeric parameter leaves, reference strains, quadrature, and material data.
At each evaluation, compute strain, coordinate Jacobians, and the required rate
contractions on-device for each environment.

Use a general `(6, local_coordinates)` Jacobian representation. Retain sparse
column storage where a field's structure guarantees it. Several strain
components may depend on the same coordinate; that case must work in the
general path.

Update the shared cell terms, kinematics executors, fixed/floating dynamics,
packed heterogeneous execution, material forces, and threadlike actuation.
Normal forward evaluation should not allocate reverse histories.

### Execution and differentiation coverage

| Entry point | First-milestone behavior |
| --- | --- |
| JAX model evaluation | Native JAX values with autodiff through the general implementation |
| JAX analytical mode | Explicit built-in local rules and shared analytical dynamics recurrences; local AD fallback for custom fields |
| JAX transformations of a Warp-backed model | Preserve explicit analytical/JAX-reference routing at the existing transformation boundary |
| Native Warp evaluation | Device evaluation of supported fields and general local motion terms |
| Native Warp directional APIs | Extend existing analytical directional operations to the new fields |
| Native Warp autodiff | Extend the recorded path from #274, including field and material parameter leaves |

JAX-side analytical differentiation of a Warp-backed model is not a claim that
the entire analytical backward pass executes in native Warp. A new standalone
native Warp analytical full-dynamics VJP engine is separate from this milestone;
native reverse differentiation uses the recorded Tape path. Keep this distinction
visible in documentation and benchmarks.

Recorded execution must retain nonlinear samples and other operands needed by
backward, avoid overwriting them, and preserve gradients through parameter
preparation. Repeated graph replay must accept updated state and numeric field
parameters at fixed layouts and addresses. Unsupported field/operation pairs
must be detected before launch. Explicit `backend="warp"` requests report an
unsupported parameterization clearly; automatic selection may choose JAX.

## 9. File responsibilities

Proposed organization:

```text
systems/gvs/
    specs.py                   # GVSSegment(strain_parameterization=...)
    params.py                  # GVSParams, GVSSegmentParams, GVSLinkParams
    structures.py              # Derived coordinate and quadrature layouts
    construction.py            # Validation and parameter preparation
    _runtime.py                # Persistent prepared data and result types
    _sampling.py               # Abscissa conversion, grouping, quadrature
    _magnus.py                 # Field-independent cell integration
    _kinematics.py             # General JAX traversal and kinematic queries
    _constitutive.py           # Sectional force and energy projection
    _dynamics.py               # Recursive dynamics assembly
    _derivatives.py            # Analytical dynamics composition
    core.py                    # Public model operations and orchestration
    strain_parameterization/
        __init__.py            # Public parameterization classes
        core.py                # StrainParameterization contract
        fixed_basis.py         # Adapter for existing basis families
        nonlinear.py           # SigmoidStrainParameterization and GaussianPulseStrainParameterization
        composition.py         # SumStrainParameterization
        _derivatives.py        # Local analytical actions and AD fallbacks

execution/warp/gvs/
    strain_parameterization.py # Native parameterization formulas
    strain_sampling.py         # Packing, evaluation, workspace ownership
    cell.py                    # General strain-to-motion integration
    recorded/...               # Preserved intermediates for native backward
```

Reuse or relocate existing `strain_bases.py` implementations under the linear
adapter rather than reimplementing them. Reuse shared material and Lie-group
utilities. Extend `utils/motion_subspace.py`, shared inertia/force derivative
modules, execution capabilities, and transformation boundaries as needed.
Keep new field-family branches out of the global chain recurrences.

## 10. Implementation sequence and release gates

All stages A–F below contribute to the first milestone. Intermediate stages
may land separately, but nonlinear forward simulation alone is not completion.

| Stage | Work | Gate |
| --- | --- | --- |
| A. Interface and ownership | Introduce parameterizations, segment-grouped parameters, coordinate metadata, packing, and the linear adapter | Existing linear models preserve physical values and derivatives after explicit migration |
| B. General JAX motion | Add sigmoid, Gaussian, composition, sampling, Magnus motion, and arbitrary-abscissa queries | Local strain derivatives and integrated kinematics agree with independent references |
| C. Mechanics integration | Canonical materials, nonlinear projection, actuation, energy, and statics | Force/energy identities and forward/inverse dynamics consistency pass |
| D. Analytical derivatives | General local actions, motion-subspace extension, shared forward/reverse recurrences, explicit Jacobians | Analytical state products and matrices agree with JAX AD, including higher-order checks |
| E. Native Warp | General device sampling, packed dynamics, directional operations, recorded autodiff | JAX/Warp value parity and recorded state/parameter gradient parity pass |
| F. Examples and performance | Runnable examples, migration documentation, regression tests, benchmarks | Both backend paths and the declared derivative coverage are documented and validated |

Stages D and E can proceed once the local mathematical contracts and JAX
reference are stable. Integrate against the current versions of #273, #276,
and #274 rather than preserving obsolete intermediate implementations.

### Stage A implementation boundary

The first implementation introduces `StrainParameterization`, `FixedBasisStrainParameterization`,
`GVSSegment(strain_parameterization=...)`, and segment-grouped `GVSParams`.
`FixedBasisStrainParameterization` supports all six existing families. `order` accepts a scalar or
one order per selected component, and preserves the supplied component order.
Its increment is expressed in physical strain units. The existing optional
`scale_rotational_basis_by_length` remains a model-level coordinate convention:
the model divides angular increments by link length when enabled. The standalone
parameterization does not know the link length.

`GVSJointParams` stores unpadded joint stiffness/damping matrices.
`GVSLinkParams` stores scalar `length` and `density`, a six-vector
`reference_strain`, a one-dimensional `cross_section_coefficients` array, and
unpadded generalized stiffness/damping matrices in the public coordinate order.
Optional sectional and tip inertias follow the existing physical conventions.
Replacing generalized matrices with canonical sectional materials belongs to
Stage C. These interim matrices remain explicit numeric inputs when geometry
changes, matching the existing update contract.

Packing produces a private `_PackedGVSParams` execution view at construction
and `with_params` boundaries. Kernels retain cached basis samples, sparse basis
columns, and existing padded arrays. A private padding-width hint preserves
explicit padding across legacy bulk updates; it carries no physical parameters.
Component permutations enter the prepared gather/scatter maps and force
projection. Canonically ordered components take the existing projection path.
The GVS model retains only the prepared arrays needed by evaluation; the full
packed parameter tree is temporary. Call `with_params` to refresh prepared data
after editing the canonical parameter tree.

A complete Stage A construction example:

```python
from soromox.systems import GVS, GVSSegment, JointSpec, FixedBasisStrainParameterization, LinkSpec

robot = GVS.from_segments([
    GVSSegment(
        joint=JointSpec(type="fixed"),
        link=LinkSpec.circular(
            length=0.2, radius=0.02, density=1000.0,
            reference_strain=[0, 0, 0, 1, 0, 0],
            young_modulus=2e3, shear_modulus=1e3,
        ),
        strain_parameterization=FixedBasisStrainParameterization(
            family="legendre", components=("kappa_y", "kappa_z"), order=1,
        ),
        num_gauss_points=5,
    ),
], backend="jax")  # The same construction supports backend="warp".
```

For incremental migration, `basis=StrainBasisSpec(...)` still lowers to
`FixedBasisStrainParameterization`, and `params.link`/`params.joint` provide computed batched views in
canonical component order. They support legacy bulk `.replace(...)` updates.
They are not leaves for `eqx.tree_at`; use the grouped paths for differentiation.
New code should use the grouped API. `GVSSegment` construction is keyword-only.

```python
segment = robot.params.segments[0]
updated_segment = segment.replace(
    link=segment.link.replace(density=1.05 * segment.link.density),
)
robot = robot.with_params(robot.params.replace(
    segments=(updated_segment, *robot.params.segments[1:]),
))
```

Stage A established the custom parameterization value contract. Stage B now
accepts custom fields for JAX kinematics; Stage C extends them to mechanics. Changing the family, components, orders, or coordinate
order requires reconstruction.

The configuration-independent path has an explicit performance gate: compare
warmed pose, dynamics, batch execution, ordinary AD, and analytical JVP/VJP costs
against the pre-change implementation. Measure construction separately. Keep
numeric packing and field-family dispatch out of per-state evaluation. Concrete
Python forward-dynamics calls enter the compiled primal directly; any traced
state, time, control, or model leaf retains the custom-JVP boundary and its
backend transformation routing. Native Warp receives the existing operand layout and retains its kernels for this adapter.
`tools/benchmarks/benchmark_gvs_linear_interface.py` records values, timings,
and compiler operation costs for one- and four-link models.

### Stage A validation results (2026-12-09)

CPU regressions covered the 122-test GVS suite, the 24-test analytical-derivative
suite, 77 material/geometry/configuration/backend tests, 38 Helicoidal tests,
24 interface and parameterization tests, and three native Warp CPU directional
checks. Focused state and parameter-gradient checks passed again after the
concrete-call optimization. Sixteen CUDA cases were skipped in that initial sandbox run; subsequent native
CUDA validation and performance measurements are recorded under Stage E and in
the [benchmark report](gvs-strain-benchmarks.md). Ruff and diff
whitespace checks passed.

The performance comparison uses `d87f35fe` as the baseline, JAX 0.11.0,
Equinox 0.13.7, FP64, and the benchmark script above. Runs were sequential,
with no test processes running, pinned to CPU 0 using `taskset -c 0` and
`JAX_PLATFORMS=cpu`. Each timing is the median of 500 warmed calls. Batch
execution uses 32 environments. Values and derivative products matched
exactly for every measured output.

| Operation | 1 link: before → after (ms) | 4 links: before → after (ms) |
| --- | ---: | ---: |
| Jitted pose | 0.0239 → 0.0234 | 0.0460 → 0.0470 |
| Jitted forward dynamics | 0.0335 → 0.0332 | 0.0773 → 0.0720 |
| Direct Python forward dynamics | 0.6220 → 0.1445 | 0.6943 → 0.2408 |
| Jitted batch of 32 | 0.2587 → 0.2605 | 1.3273 → 1.3333 |
| Autodiff JVP | 0.0612 → 0.0601 | 0.1716 → 0.1724 |
| Autodiff VJP | 0.0781 → 0.0789 | 0.1993 → 0.1985 |
| Analytical JVP | 0.0514 → 0.0519 | 0.1428 → 0.1417 |
| Analytical VJP | 0.0629 → 0.0621 | 0.1608 → 0.1623 |

Compiled dynamics, batch, and derivative kernels have identical compiler
estimates for floating-point operations, transcendental operations, and bytes
accessed. Pose operation counts are unchanged, with slightly fewer estimated
bytes accessed. Warm compiled timings are within about 2.2% of baseline or
faster; direct Python forward-dynamics calls are faster. These measurements
cover the tested linear layouts, rather than establishing a performance bound
for every model or device.

Cold construction, including initialization and compilation, was measured
separately: 1 link: 2.36 → 2.45 s; 4 links: 1.85 → 1.98 s.
The interface adds construction and validation work; the performance gate above
applies to repeated state evaluation.

### Stage B implementation boundary

Stage B adds `SigmoidStrainParameterization`, `GaussianPulseStrainParameterization`, and `SumStrainParameterization`, plus
custom `StrainParameterization` implementations, to JAX sampling and kinematics.
A robot may mix parameterizations, coordinate counts, and quadrature rules.
Each field receives only its active local coordinates in the declared order.
The static structure records its coordinate count and PyTree layout; numeric
array leaves remain in `params.segments[i].strain_parameterization`.
`with_params` accepts numeric updates with the same layout, shape, and dtype.
Changing a field type, static option, coordinate layout, or array shape requires
reconstruction.

`SigmoidStrainParameterization` uses `(amplitude, slope, center)` per selected component and
`GaussianPulseStrainParameterization` uses `(amplitude, width, center)`. Their formulas are
`a * sigmoid(-b * (s_normalized - c))` and
`a * exp(-(b * (s_normalized - c))**2)`, respectively. Gaussian width is an
inverse normalized length scale. `SumStrainParameterization` concatenates child coordinates and
adds increments; the model adds reference strain once. Zero amplitude or zero
slope/width can make shape coordinates unidentifiable. No regularization or
implicit coordinate transformation is applied.

```python
import jax.numpy as jnp
from soromox.systems import (
    GVS, GVSSegment, JointSpec, LinkSpec,
    SigmoidStrainParameterization, GaussianPulseStrainParameterization, SumStrainParameterization,
)

robot = GVS.from_segments([
    GVSSegment(
        joint=JointSpec(type="fixed"),
        link=LinkSpec.circular(
            length=0.3, radius=0.02, density=1000.0,
            reference_strain=[0, 0, 0, 1, 0, 0],
            young_modulus=2e3, shear_modulus=1e3,
        ),
        strain_parameterization=SumStrainParameterization(
            SigmoidStrainParameterization(components=("kappa_y",)),
            GaussianPulseStrainParameterization(components=("kappa_z",)),
        ),
        num_gauss_points=10,
    ),
], backend="jax")
q = jnp.array([0.3, 4.0, 0.4, -0.2, 3.0, 0.6])
qd = jnp.array([0.02, 0.01, 0.0, -0.01, 0.0, 0.01])
s = jnp.array(0.23)  # global reference backbone coordinate, in metres
strain = robot.strain(q, s)
G = robot.strain_jacobian(q, s)  # (6, num_coordinates)
pose, J = robot.forward_kinematics_and_jacobian_inertialframe(q, s)
J, Jdot = robot.jacobian_and_time_derivative_inertialframe(q, qd, s)
```

`strain` and `strain_jacobian` have matching `_abscissa_batched` methods.
At a joint, the default query selects the proximal link, matching existing
kinematics. The optional static `segment_index` on scalar strain queries selects
one side explicitly. Strain Jacobians differentiate full configuration
coordinates and have zero base/joint columns. Geometric Jacobians map generalized
velocities, so their width differs from the strain Jacobian for a floating base.
All general kinematics queries support fixed and floating bases.

Implementation responsibilities:

- `strain_parameterization/nonlinear.py` defines the two smooth fields;
  `composition.py` defines addition and coordinate concatenation.
- `_sampling.py` evaluates physical strain, its true coordinate Jacobian,
  `DG(q_link)[qd_link]`, and normalized spatial derivatives. The existing
  model-level angular length scaling also applies to these fields.
- `_magnus.py` computes cell twist, its coordinate Jacobian, twist rate, and
  zero-coordinate-acceleration bias from general strain samples.
- `_kinematics.py` performs JAX segment traversal, full/partial cell integration,
  pose and body/inertial Jacobian evaluation, and quadrature/tip queries.
  Partial cells resample the field at their own two Magnus abscissae. Static
  scan bounds permit reverse-mode differentiation at arbitrary abscissae.
- `core.py` selects the general traversal using static field types. Models made
  entirely of exact `FixedBasisStrainParameterization` instances retain their existing cached basis
  arrays and kernels. No general sampling, Hessian computation, or per-state
  field packing is added to that path.

General Jacobian rates and higher derivatives currently use JAX AD of the
correct nonlinear expressions. They include both field and Magnus dependence.
Enabling `custom_jvp_mode` remains compatible with these kinematics; this does
not claim completion of Stage D's explicit analytical dynamics derivatives.

Stage B initially rejected configuration-dependent strain mechanics and used temporary zero material
projections for geometry preparation. Stage C replaces that limitation with
canonical materials and general mechanics, described below. Native nonlinear
Stage E subsequently adds native execution for supported built-in fields.

### Stage B validation results (2026-12-09)

Validation covers 12 nonlinear kinematics checks and 24 interface/adapter checks,
plus 56 targeted existing GVS regressions and 27 analytical-derivative/native
Warp CPU regressions (one CUDA case skipped). The nonlinear checks include:

- Closed-form sigmoid/Gaussian derivatives and composed Magnus acceleration.
- An independent SciPy ODE reference and convergence under quadrature refinement.
- Mixed chains, unequal quadrature counts, moving joints, floating bases,
  arbitrary partial cells, boundaries, and batched queries.
- Pose derivatives, geometric Jacobians, Jacobian rates, spatial derivatives,
  reverse-mode AD, and the shared `SoftRobot` Jacobian interface.
- Numeric field and length gradients through `with_params`, padded local
  sampling, fresh-construction parity, and mixed input/model precision.
- General traversal versus cached linear kernels, including angular scaling,
  quadrature contracts, and an assertion that existing linear evaluation never
  enters the general traversal.
- Explicit rejection of unsupported nonlinear material/dynamics operations and
  native Warp operand construction.

Ruff and whitespace checks pass. These results cover CPU execution; nonlinear
GPU performance and the later mechanics/analytical/Warp stages are not validated.

The Stage B performance comparison uses the saved Stage A implementation as its
baseline, with the same benchmark script, FP64, sequential runs pinned to CPU 0,
and 500 warmed calls per operation. No test processes ran during measurement.
Every measured output is bitwise identical, including ordinary and analytical
state derivative products. Compiler estimates for floating-point operations,
transcendental operations, and bytes accessed are identical for all compiled
operations in both layouts.

| Operation | 1 link: Stage A → B (ms) | 4 links: Stage A → B (ms) |
| --- | ---: | ---: |
| Jitted pose | 0.0209 → 0.0214 | 0.0437 → 0.0441 |
| Jitted forward dynamics | 0.0326 → 0.0304 | 0.0716 → 0.0722 |
| Direct Python forward dynamics | 0.1430 → 0.1446 | 0.2421 → 0.2411 |
| Jitted batch of 32 | 0.2541 → 0.2520 | 1.2954 → 1.2884 |
| Autodiff JVP | 0.0588 → 0.0570 | 0.1687 → 0.1679 |
| Autodiff VJP | 0.0749 → 0.0756 | 0.1979 → 0.1944 |
| Analytical JVP | 0.0487 → 0.0490 | 0.1361 → 0.1349 |
| Analytical VJP | 0.0592 → 0.0596 | 0.1570 → 0.1541 |

Warm timings are at most 2.3% slower, with most slightly faster. Cold construction
was 2.417 → 2.343 s for one link and 1.645 → 1.643 s for four links. These are
measurements of the tested linear models on CPU, not a bound across devices or
configurations. General-field performance will be tuned separately; the current
general batched queries vectorize scalar traversals and do not share prefixes.

### Stage C implementation boundary

Stage C implements JAX mechanics for general strain parameterizations. The
nonlinear path prepares each joint and Magnus cell's body motion subspace,
relative velocity, and acceleration bias, then uses the existing spatial
forward/backward dynamics sweep. The bias includes the changing strain
Jacobian and the changing exponential tangent map. Mixed linear/nonlinear
chains, unequal quadrature rules, moving joints, floating bases, and full
sectional/tip inertias use the same conventions as the linear implementation.

Physical material data lives in `params.segments[i].link.material`:

- `IsotropicMaterial` stores scalar Young's modulus, shear modulus or Poisson's
  ratio, and optional material damping. Sectional operators use the current
  geometry and the existing shear/torsion laws.
- `SectionalLinearMaterial(elastic=..., viscous=...)` stores symmetric positive
  semidefinite `(6, 6)` physical sectional operators in angular-first order.
  Omitting `viscous` gives zero damping. These operators are already sectional;
  changing radius does not rescale them.
- Material-backed links have `stiffness=None` and `damping=None`. Linear fields
  receive prepared constant generalized matrices; general fields project
  `G.T @ Sigma @ Psi` and `G.T @ Upsilon @ G` at the current configuration.
  Material parameters are not duplicated as editable generalized matrices.

Construction uses `LinkSpec.material`:

```python
import jax.numpy as jnp
from soromox.systems import (
    GVS, GVSSegment, JointSpec, LinkSpec, IsotropicMaterial, SigmoidStrainParameterization,
)

robot = GVS.from_segments([
    GVSSegment(
        joint=JointSpec.fixed(),
        link=LinkSpec.circular(
            length=0.3, radius=0.02, density=1000.0,
            reference_strain=[0, 0, 0, 1, 0, 0],
            material=IsotropicMaterial(
                young_modulus=1e6, poisson_ratio=0.45,
                material_damping_coefficient=100.0,
            ),
        ),
        strain_parameterization=SigmoidStrainParameterization(components=("kappa_y",)),
        num_gauss_points=10,
    ),
], backend="jax")
q = jnp.array([0.3, 4.0, 0.4])
qd = jnp.zeros_like(q)
mass, convective, gravity = robot.dynamics_terms(q, qd)
elastic = robot.elastic_force(q)
elastic_tangent = robot.elastic_force_derivative_q(q)
viscous = robot.damping_matrix(q)
energy = robot.total_energy(q, qd)
required_effort = robot.inverse_dynamics(q, qd, jnp.zeros_like(qd))
```

`with_isotropic_material(IsotropicMaterialParams(...))` now stores one canonical
material per link. Grouped `with_params` edits refresh the prepared linear
matrices, inertias, and geometry arrays. `update_link_params` also preserves
materials when applying batched geometry updates. For example:

```python
segment = robot.params.segments[0]
link = segment.link.replace(
    length=0.35,
    material=segment.link.material.replace(young_modulus=1.2e6),
)
robot = robot.with_params(robot.params.replace(
    segments=(segment.replace(link=link),),
))
```

Legacy linear models constructed with scattered moduli or explicit generalized
matrices retain their Stage A parameter semantics and cached kernels. General
fields constructed with legacy isotropic moduli are converted to canonical
materials. Explicit generalized matrices on a general field are rejected;
there is no unique sectional material to recover from them. New GVS code should
use `LinkSpec.material`; PCS retains its existing construction interface.

For material-backed parameters, use the grouped parameter paths. The old
`params.link` batched view cannot infer material projections without the model's
static geometry and is unavailable. Query `elastic_force_derivative_q(q)` for
elastic tangents and `damping_matrix(q)` for viscosity. `stiffness_matrix()`
remains a compatibility query for linear fields and raises for general fields.
`link_matrices_from_material` similarly applies only to fixed linear bases.

`CoordinateImpedance` supplies explicit coordinate-space spring/damper matrices
with selected internal coordinate indices and an explicit rest configuration.
It is installed through `passive_elements`; it does not represent rod material.
For example, `CoordinateImpedance(coordinate_indices=(0, 2),
stiffness=jnp.eye(2), damping=0.1*jnp.eye(2),
rest_configuration=jnp.array([0.2, 0.5]))` acts only on those two internal
coordinates, including on floating-base models.

Actuation and passive routed elements use the general sampling boundary for
strain, true coordinate Jacobians, and spatial derivatives. Fixed material-frame
tendons include configuration-dependent projection and capstan turn-rate
integration. Straight-span routing uses general link kinematics. Affine strain
and motion-increment derivative shortcuts remain restricted to linear fields;
unsupported shortcuts fall back to JAX differentiation. Public force, energy,
forward/inverse dynamics, and static force-balance queries now work on general
fields. Stage C used JAX differentiation for general state derivatives; Stage D
extends their analytical implementation below. At the Stage C/D boundary, native Warp execution was still deferred. Stage E
now lowers the built-in fields natively and preserves JAX fallback for custom fields.

Material evaluation resides in `_constitutive.py`; motion preparation and
the spatial sweep reside in the common `_dynamics.py` implementation. Existing linear models do not
enter general per-state sampling or force projection. Canonical linear material
projection happens during preparation and parameter updates, preserving the
constant-matrix runtime path.

### Stage C validation results (2026-12-09)

The configuration-dependent strain mechanics tests cover an independent nonlinear change of
coordinates against a linear robot, including transformed inertia, acceleration
bias, gravity, elastic effort, viscosity, and energy. They also cover floating
bases, full sectional and tip inertia, mixed sigmoid/Gaussian and linear chains,
moving joints, unequal quadrature, material and geometry gradients, forward and
inverse dynamics, and short rollout gradients. Energy gradients, the kinetic
energy power identity, tendon virtual work, straight-span routing, capstan
friction, passive attachments, and a static equilibrium are checked separately.

The existing interface, nonlinear kinematics, solid/hollow material, constitutive
law, shared continuum, state derivative, and native Warp CPU suites were run.
The dedicated constitutive-law suite passed 100 tests; shared continuum passed
54; solid-material projection passed 24; state derivatives and native Warp CPU
passed 27 with one CUDA-only skip. Native Warp operand builders explicitly reject
general fields, including the shared relative-kinematics and actuation builders.

The linear performance comparison used the Stage B source snapshot and sequential
CPU runs pinned to one core, with 500 warmed repetitions for one- and four-link
robots. It includes pose, forward dynamics, batch size 32, and ordinary/analytical
JVP and VJP evaluation. Run `tools/benchmarks/benchmark_gvs_linear_interface.py`
with an output prefix; add `--canonical-material` to exercise the new interface.

| Check | Existing linear construction | Canonical linear material |
| --- | --- | --- |
| Compiled operation counts versus Stage B | Identical | Identical |
| Maximum absolute output difference | Bitwise identical | `1.43e-13` |
| Largest warmed timing increase | 3.2% | 4.2% |
| Cold construction change, one/four links | -0.6% / +7.4% | +53.6% / +33.3% |

These are single-machine measurements, not universal timing bounds. Canonical
materials add validation and projection during construction; the compiled linear
runtime retains its existing cost. Construction and repeated parameter-update
performance remain candidates for Stage F profiling.

### Stage D implementation boundary

Enable analytical differentiation with `custom_jvp_mode(True)` before tracing
or compiling application functions. The public construction and query interfaces
are unchanged. Ordinary JAX differentiation remains available with the mode
disabled; changing this flag requires retracing already compiled functions.

```python
import jax
from soromox import custom_jvp_mode

y = robot.pack_state(q, qd)
with custom_jvp_mode(True):
    rhs = jax.jit(lambda state: robot.forward_dynamics(0.0, state))
    value, direction = jax.jvp(rhs, (y,), (jnp.ones_like(y),))
    state_jacobian = robot.forward_dynamics_state_jacobian(0.0, y)
```

Local rules reside in `strain_parameterization/_derivatives.py`, outside the
user classes. Sigmoid and Gaussian profiles have explicit derivatives through
the order required by a changing strain-Jacobian rate. `SumStrainParameterization` composes
independent coordinate blocks. Linear fields retain their cached basis path.
The local action handles coordinate, rate, reference-strain, normalized-abscissa,
and angular-scale directions. Custom fields use local JAX differentiation and
can include numeric parameter leaves. Third derivatives are contracted directly;
an individual action never constructs a dense third derivative tensor.

The common `_derivatives.py` module combines these sample actions through the
two-point Magnus algebra and the existing SE(3) tangent-map derivatives. It supplies both
scalar local actions and prepared derivative blocks to the shared spatial
forward/reverse recurrences. The motion-subspace utility now accepts
`D²G[qd, qd]` in addition to `DG[qdd]`; the wrench-projection utility accepts a
contracted changing-basis contribution. The constant-Hessian optimization still
applies only to structurally linear strain fields.

Supported analytical state operations include dynamics terms, inertial and
inverse-dynamics actions, forward-dynamics JVPs/VJPs, batched direction columns,
and explicit state/input/external-force Jacobians. Scalar pullbacks use the
existing global reverse recurrence and transpose local actions, without
assembling a full state Jacobian. CPU forward derivatives reuse spatial inertia
factors; accelerator derivatives reuse the dense solve. Fixed/floating bases,
mixed fields, and full sectional/tip inertias share these recurrences.

Material derivatives include both virtual-work terms:
`delta(G).T @ Sigma @ Psi + G.T @ Sigma @ G @ delta(q)`.
Viscous tangents include both changing factors of `G.T @ Upsilon @ G`.
Fixed material-frame tendon length Hessians include the changing `G` term and
feed the existing frictionless actuator and routed impedance rules. General
straight-span routing, friction, and unsupported component laws retain their
component-level AD fallbacks. Their presence does not disable analytical inertia
derivatives for the complete model.

Physical and field-parameter directions retain the existing JAX parameter
fallback, including geometry preparation and short rollouts. Floating-base
energy also retains the shared JAX fallback. These derivatives remain supported,
but are not described as wholly analytical. Built-in local rules and state
recurrences remain differentiable under higher-order JAX transformations.
Stage E adds native configuration-dependent sampling and directional kernels,
as described below.

Configuration-dependent cases live in the standard `test_gvs.py` and
`test_gvs_derivatives.py` suites alongside linear cases. Dynamics and analytical
derivative preparation share the existing `_dynamics.py` and `_derivatives.py`
modules. The separate strain-parameterization unit tests cover the common
interface, including the linear adapter.

### Stage D validation results (2026-12-09)

Targeted CPU checks covered 24 kinematics/mechanics cases in `test_gvs.py`,
49 derivative cases in `test_gvs_derivatives.py`, and 26 motion-subspace utility
cases. These include the existing linear regressions and the integrated
configuration-dependent cases:

- Local value, spatial, Jacobian-rate, parameter, and higher-order actions for
  sigmoid, Gaussian, summed, and custom fields.
- Forward actions, shared direction columns, and reverse recurrences against
  JAX AD, including mixed chains, moving joints, unequal quadrature, floating
  bases, and full sectional/tip inertias.
- Public forward/inverse dynamics, explicit state matrices, energy identities,
  material tangents, and geometry/material/field-parameter rollout gradients.
- Fixed and floating tendon actuator/passive-force derivatives. The floating
  checks distinguish quaternion coordinate columns from velocity rows.
- The existing recurrence-dispatch test now includes sigmoid strain and rejects
  fallback to the full dynamics AD rule.

Scalar products and higher derivatives are checked against ordinary JAX AD;
rollout parameter gradients also have a central-difference check. GPU execution
and native configuration-dependent Warp kernels are not claimed by these checks.

The linear benchmark compared a Stage C source snapshot with Stage D, running
sequentially on one pinned CPU core with 500 warmed repetitions per query.
Both one-link and four-link models were checked.

| Check | Stage D versus Stage C |
| --- | --- |
| Pose, dynamics, batch, ordinary/analytical JVP/VJP outputs | Bitwise identical |
| Compiler operation and memory-access estimates | Identical |
| Largest warmed timing increase | 2.5% (four-link pose) |
| Warmed forward dynamics, one/four links | -0.8% / +1.1% |
| Warmed analytical JVP, one/four links | -0.3% / -0.1% |
| Warmed analytical VJP, one/four links | -2.0% / -0.8% |
| Cold construction, one/four links | -1.0% / -0.05% |

These single-machine timings include normal measurement variation; they do not
establish universal speedups. The identical compiler costs confirm that the
configuration-independent runtime path has retained its computation structure.
Reproduce the comparison with `benchmark_gvs_linear_interface.py` and separate
`PYTHONPATH` roots for the two source snapshots, as in Stage C.

### Migration requirements

- Convert `basis=StrainBasisSpec(...)` to
  `strain_parameterization=FixedBasisStrainParameterization(...)`.
- Migrate canonical parameter access to `params.segments[i]` and generate
  backend arrays through shared preparation.
- Replace `strain_and_basis` consumers with strain/Jacobian sampling.
- Replace generalized matrix material descriptions with canonical sectional
  materials or explicit coordinate-space passive-force components.
- Replace `stiffness_matrix()` consumers with an appropriate elastic-force
  derivative or explicit passive-law matrix.
- Audit initial conditions, controllers, saved configurations, examples, and
  parameter-identification code against the declared coordinate order.
- Make angular-coordinate scaling explicit in the linear migration adapter.
  Any link-length-dependent conversion must use the current length and propagate
  its derivatives; do not bake an initial length into a cached field parameter.
  Transform coordinates, rates, and generalized forces consistently. The runtime
  sampling boundary always exposes physical strain values and derivatives.

### Stage E implementation boundary

Native Warp supports `FixedBasisStrainParameterization`, `SigmoidStrainParameterization`, `GaussianPulseStrainParameterization`, and
recursive `SumStrainParameterization`. `GVSStrainOperands` lowers these definitions once into
term kinds, local coordinate indices, basis metadata, and dense six-component
weights. Kernels evaluate the increment, true coordinate Jacobian, rate, and
contracted second derivative. This representation permits a coordinate to
influence multiple strain components; there is no sparse-row assumption in the
configuration-dependent path. Physical angular scaling still uses link length.

`GVSOperands`, `GVSFloatingOperands`, and `GVSKinematicsOperands` carry an optional
`strain_parameterization` descriptor. For an entirely linear model it is `None`:
ordinary execution retains cached sparse bases and the existing specialized
kernels, including the constant-strain shortcut. General fields use the same
Magnus/SE(3) functions, joint terms, chain sweeps, inertia projection, and floating
base composition. Ordinary execution does not allocate recorded histories.

Partial-cell poses and true Jacobians resample the field at the query's Magnus
points. Native directional APIs accept `strain_parameterization=descriptor` and
retain the existing matrix-free forward and transpose traversals. Set the
sampler's `mapping` to the link-local/global map and `global_coordinates=1` for
sample queries; cell sampling uses gathered `q_link` and `qd_link`. Packed cell,
pose, Jacobian, and directional descriptors use these same numerical functions.

`GVSMaterialOperands` prepares sectional elastic/viscous operators and authored
coordinate-space contributions. Native material integration returns energy,
elastic effort, and damping. Fixed-routing threadlike actuation evaluates strains
and projects local moments through the true Jacobian. General fused dynamics and
actuation compose the shared native executors. The existing measured performance
gates for entirely linear actuation remain in force; explicit Warp requests for
supported configuration-dependent fields can use the native actuation path.

The recorded infrastructure from [PR #274](https://github.com/phi-lab-research/soromox/pull/274)
was integrated from `d78bcbc0698912cef53d75b7d66dc67ea179b94c`, then adapted to the
segment-grouped parameters and general fields. This includes `RecordedGraph`,
physical parameter preparation, and fixed/floating heterogeneous dynamics and
threadlike recordings. `DifferentiableGVSMaterial` adds retained sectional
contributions for material differentiation. Numeric intermediate containers and
explicit coordinate maps preserve adjoints on the installed Warp version;
recorded kernels call the same local formulas as ordinary execution.

Record `GVSDesignParameters.prepare()` inside the Tape to differentiate physical
lengths, density, section dimensions, moduli, and damping. Prepared material
outputs now include `elastic_diag` and `viscous_diag`; general fields use those
sectional operators, not the legacy constant projected matrices. Native field
mixing weights are gradient-enabled device leaves. Each fresh evaluation retains
its inputs and workspace until backward finishes. Fixed-address replay reads
updated state, physical leaves, and field weights. For a recording containing
material energy accumulation, pass its energy buffer in `RecordedGraph(...,
zero=(energy,))` so each replay starts that accumulator at zero.

JAX transformations of a Warp-backed model continue to use the analytical/JAX
reference boundary. Native Tape differentiation is distinct from JAX-side
analytical differentiation. Material dispatch has the same distinction. No new
standalone native analytical full-dynamics VJP engine is introduced.

Coverage and current limits:

- CPU native values and Tape gradients are checked against JAX and finite
  differences in the existing GVS, directional, actuation, and packed tests.
- Tests cover fixed/floating systems, mixed fields, component permutations,
  partial cells, dense component coupling, heterogeneous recordings, repeated
  evaluations, sectional response, and physical parameter gradients.
- CUDA graph tests update state and field weights at fixed addresses. The
  publication validation passed all 11 selected CUDA directional and graph replay
  cases on an RTX 5090 with host device access. CPU and native CUDA performance
  measurements against `origin/main` are in the
  [benchmark report](gvs-strain-benchmarks.md).
- Custom Python/JAX fields without a native adapter fail before native launch;
  automatic selection can use JAX. Native straight-span relative kinematics for
  configuration-dependent fields remains unsupported and raises explicitly.
- The low-level recorded material evaluator accepts internal configurations;
  the model-facing wrapper handles floating-base padding and passive attachments.
- Material parameter preparation supports its declared isotropic/profile layouts;
  arbitrary dense sectional operators can be supplied directly as material operands.

### Stage E validation results (2026-12-09)

The shared regression run completed with 202 passing tests and 20 skips across
`tests/systems/test_gvs.py`, packed Warp stages, threadlike actuation, and fused
dynamics. It excluded the automatic-differentiability and convergence groups;
focused derivative tests were run separately. Existing architecture checks also
passed. New coverage lives in the existing Warp GVS, directional, and actuation
test files and uses the shared model fixture.

Focused checks passed for the four supported field layouts (linear, sigmoid,
Gaussian, and mixed), including fixed/floating state and velocity Tape gradients,
mixed fields with full inertia, matrix-free directional products and their
transpose identity, dense component coupling, sectional material derivatives,
heterogeneous physical parameter derivatives, threadlike state/control and length
derivatives, and JAX transformations of Warp-backed models. The initial sandbox
run skipped CUDA graph replay. A subsequent run with host GPU access passed all
11 selected CUDA directional and graph replay tests (50 deselected), including
fixed/floating directional products and state/field updates between replays.

The linear timing comparison uses the saved Stage D source snapshot, FP64,
sequential runs pinned to CPU 0, and 500 warmed evaluations per case. The existing
`benchmark_gvs_linear_interface.py --warp` now measures native dynamics and
sampled poses/Jacobians alongside its JAX and derivative checks. Compiling the
ordinary affine cell kernels in independent Warp modules avoids a CPU compiler
regression from the larger collection of general kernels; their sampling and
SE(3) formulas remain shared with recorded evaluation.

Representative warmed median times in milliseconds (Stage D → Stage E):

| Linear operation | One segment | Four segments |
| --- | ---: | ---: |
| JAX forward dynamics | 0.03279 → 0.03214 | 0.07271 → 0.07224 |
| Native Warp dynamics terms | 0.18460 → 0.18557 | 0.21157 → 0.21273 |
| Native Warp dynamics terms, batch 32 | 0.31898 → 0.31608 | 1.09288 → 1.07389 |
| Native Warp sampled poses, batch 32 | 0.28972 → 0.28011 | 0.54943 → 0.54442 |
| Native Warp sampled poses/Jacobians, batch 32 | 0.33858 → 0.32650 | 0.79313 → 0.78727 |
| Analytical forward-dynamics JVP | 0.04873 → 0.04782 | 0.13313 → 0.13857 |
| Analytical forward-dynamics VJP | 0.05751 → 0.05770 | 0.15357 → 0.15690 |

Across all warmed queries, timing changes ranged from −3.6% to +5.0%; native
Warp queries ranged from −3.6% to +4.1%. All saved outputs were bit-for-bit
identical and all reported compiler cost dictionaries matched. These CPU results
show no significant linear-path regression in the measured layouts; they do not
establish CUDA performance or a bound for every model shape. Ruff and
`git diff --check` also passed. After the compilation change, the final architecture,
packed-stage, and linear/mixed native-gradient rerun passed 15 tests with four
CUDA skips.

## 11. Validation and performance plan

Add focused tests alongside each stage, using the existing GVS, motion-subspace,
dynamics-Jacobian, and Warp suites as the regression baseline.

### Independent references and representative models

1. Existing linear models expressed through the new interface.
2. A smooth invertible coordinate transformation of an existing linear model,
   such as `r = q + alpha * q**3` with positive `alpha`. This supplies an
   independent transformed-dynamics reference and exercises third derivatives.
3. Configuration-dependent sigmoid and Gaussian examples with amplitude and
   shape coordinates away from singular configurations.
4. A field where one coordinate affects multiple strain components.
5. Mixed linear/nonlinear segments, moving joints, floating bases, and full
   inertia tensors.
6. Tendon actuation and routed passive elements using the general sampling
   path; include each supported routing/friction derivative capability.

### Numerical checks

- Value/Jacobian/Hessian-contraction checks for each built-in field, spatial
  derivatives, and composition.
- Third-derivative actions against JAX AD and selected finite-difference or
  complex-step checks where the operations support them.
- Pose derivatives against propagated velocities and accelerations.
- Symmetric mass matrices, valid-coordinate inertia solves, and consistency
  between forward and inverse dynamics.
- Elastic effort against the energy gradient, elastic tangent against its
  derivative, viscous dissipation, and the energy-consistent Coriolis identity.
- JVP/VJP duality, explicit Jacobian agreement, field/material/geometry parameter
  gradients, and floating-base coordinate-rate derivatives.
- JIT and batching composition, JAX Hessian-vector products, and gradients
  through short explicit and implicit integration runs.
- Native Warp Tape state and parameter gradients, fresh recordings, repeated
  backward calls, and graph replay after changing numeric field parameters.
- Quadrature refinement for sharply localized shapes to separate discretization
  error from derivative error.

Use scaled tolerances appropriate to dtype, conditioning, and the existing
suite. Compare implementations at identical discretization before studying
quadrature convergence. If MATLAB fixtures are exported, pin the archive
revision and record normalization, coordinate ordering, and integration choices.

### Coordinate validity

Test zero amplitude, vanishing slope/width, overlapping composed modes, and very
localized shapes. Distinguish mathematically rank-deficient coordinates from
implementation errors. Provide valid example initializations and diagnostic
utilities; avoid adding hidden regularization to make invalid charts solvable.
Value finiteness alone is not evidence that the mass matrix is invertible.

### Performance

Benchmark linear and nonlinear models separately. Include individual systems,
heterogeneous batches, fixed/floating bases, increasing segment counts, and
multiple quadrature resolutions. Report compilation/preparation, steady-state
forward evaluation, JVP, VJP, explicit Jacobian, rollout-gradient cost, and
memory usage separately.

For Warp, distinguish ordinary forward execution, fresh Tape recordings, and
graph replay. For analytical gradients, identify where the calculation executes
and where local AD fallback is used. Preserve specialized linear execution and
avoid a general-field memory penalty on existing linear models unless measured
results justify the tradeoff.

## 12. Later milestone: explicit time dependence

After the first milestone is complete, extend the parameterization and sampling
contracts to admit explicit time, strain time partials, and mixed derivatives.
That work includes time propagation through public APIs, prescribed-motion
velocity and acceleration offsets, material damping and tendon-rate offsets,
energy changes, time gradients, and device time inputs for replay.

The initial `increment(s_normalized, q)` interface does not include an unused
time argument. Local integration already consumes evaluated motion quantities,
providing a suitable boundary for the later extension. Treat that extension as
an explicit API revision when its requirements are implemented.
