"""Benchmark linear and configuration-dependent GVS parameterizations.

Run with a JSON/NPZ output prefix as the first argument. Add
``--canonical-material`` to measure the physical-material interface. To measure an older
checkout, point PYTHONPATH at that checkout's src directory. Run sequentially
on an otherwise idle machine. Results include cold construction, warmed public
and jitted execution, state AD/analytical products, and compiler operation costs.
The legacy construction spelling intentionally makes this script run on either
side of the interface migration; adapter equivalence is covered by unit tests.
Add ``--warp`` to include native Warp dynamics and sampled kinematics for
batches of one and 32.
Set WARP_CACHE_PATH to a writable cache directory before running.
Use ``--strain sigmoid|gaussian|mixed`` for configuration-dependent fields;
these require the new interface and use canonical physical materials. Select
model sizes with ``--segments 1 4`` and repetitions with ``--repetitions 500``.
Use ``--quadrature-points`` for the per-segment quadrature count and
``--linear-order`` for Legendre order (including the linear child of mixed fields).
Order 2 gives six coordinates per segment for all four field layouts.
Select the device with JAX_PLATFORMS=cpu or JAX_PLATFORMS=cuda. Use
``--skip-derivatives`` for a forward-only sweep.
Add ``--profile`` for local motion preparation, elastic force, damping, dynamics
terms, and the general pose traversal (including with the same fixed-basis model).
With ``--native-graph``, add ``--native-cell-profile --native-column-reference``
to compare shared preparation with the column-parallel reference using interleaved
CUDA-event timings. Use ``--native-cpu --native-cell-profile`` to time resident
CPU cell/chain launches and each stage separately. ``--native-batch-sizes`` selects
batch sizes for either native measurement.
"""

import argparse
import inspect
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from soromox import custom_jvp_mode
from soromox.systems import GVS, GVSSegment, JointSpec, LinkSpec, StrainBasisSpec

jax.config.update("jax_enable_x64", True)


def native_execution_times(
    model,
    q,
    qd,
    repetitions,
    *,
    batch_sizes=(1, 32),
    profile_cells=False,
    column_reference=False,
    device_alias="cuda:0",
):
    """Time shared native cell/chain kernels with fixed joints and gathered states.

    Capture 20 evaluations per graph to amortize host launch overhead. Joint
    operators and local coordinate gathers are prepared once for these fixed-joint
    models. CUDA events measure device execution; JAX dispatch, material forces,
    and the acceleration solve are excluded. CPU measurements time synchronous
    native launches, including Python argument packing, with resident arrays.
    """
    import warp as wp

    from soromox.execution.warp.gvs.cell import launch_homogeneous_cell_terms
    from soromox.execution.warp.gvs.chain import launch_homogeneous_persistent_chain
    from soromox.execution.warp.gvs.executor import _gather_local, _local_dynamics_terms
    from soromox.execution.warp.gvs.operands import GVSOperands, GVSPipelineShapes

    device = wp.get_device(device_alias)
    block_dim = 1 if device.is_cpu else 128
    label = "native_cpu" if device.is_cpu else "graph"
    operands = GVSOperands.from_model(model, block_dim=block_dim)
    field = getattr(operands, "strain_parameterization", None)
    timings, outputs = {}, {}
    for batch_size in batch_sizes:
        q_batch = jnp.broadcast_to(q, (batch_size, q.size))
        qd_batch = jnp.broadcast_to(qd, (batch_size, qd.size))
        local = _local_dynamics_terms(operands, q_batch, qd_batch)
        names = (
            "joint_adjoint",
            "joint_adjoint_dot",
            "joint_tangent",
            "joint_tangent_dot_qd",
            "joint_velocity",
            "cell_adjoint",
            "cell_tangent_local",
            "cell_link_velocity",
            "cell_step_velocity",
            "cell_tangent_velocity_dot",
        )
        width = operands.max_dof
        columns = (6, 6, q.size, 1, 1, 6, width, 1, 1, 1)
        values = {
            name: np.asarray(value).reshape(-1, cols)
            for name, value, cols in zip(names, local, columns, strict=True)
        }
        values.update(
            q_link=np.asarray(
                _gather_local(q_batch, operands.link_local_to_global)
            ).reshape(-1, width),
            qd_link=np.asarray(
                _gather_local(qd_batch, operands.link_local_to_global)
            ).reshape(-1, width),
            qd=qd_batch,
            basis_z1=np.asarray(operands.link_basis_z1_values).reshape(-1, width),
            basis_z2=np.asarray(operands.link_basis_z2_values).reshape(-1, width),
            basis_rows=operands.link_basis_rows,
            reference_z1=np.asarray(operands.link_reference_z1).reshape(-1, 6),
            reference_z2=np.asarray(operands.link_reference_z2).reshape(-1, 6),
            segment_lengths=operands.segment_lengths,
            cell_widths=np.asarray(operands.cell_widths).reshape(-1),
            num_cells=np.array([operands.num_cells], dtype=np.int32),
            order_zero=np.array([0], dtype=np.int32),
            global_to_local=operands.link_global_to_local,
            active_dofs=operands.active_dofs_per_segment,
            weighted_masses=np.asarray(operands.weighted_inertias).reshape(
                -1, operands.weighted_inertias.shape[-1]
            ),
            gravity_base=operands.gravity_base,
            lanes_per_block=np.array([block_dim], dtype=np.int32),
        )
        shapes = GVSPipelineShapes.from_operands(operands, batch_size=batch_size)
        values.update(
            {name: np.zeros(shape) for name, shape in shapes.chain_outputs().items()}
        )
        if field is not None:
            for name in ("kinds", "coordinates", "basis", "weights", "starts"):
                values[name] = getattr(field, name)
        arrays = {
            name: wp.array(
                np.asarray(value),
                dtype=wp.int32
                if np.issubdtype(np.asarray(value).dtype, np.integer)
                else wp.float64,
                device=device,
            )
            for name, value in values.items()
        }
        arrays.update(
            block_dim=block_dim,
            adjoint=arrays["cell_adjoint"],
            tangent_local=arrays["cell_tangent_local"],
            link_velocity=arrays["cell_link_velocity"],
            step_velocity=arrays["cell_step_velocity"],
            tangent_velocity_dot=arrays["cell_tangent_velocity_dot"],
        )
        cell_launch = launch_homogeneous_cell_terms
        if field is not None:
            from soromox.execution.warp.gvs.cell import launch_parameterized_cell_terms

            cell_launch = launch_parameterized_cell_terms
            arrays["angular_scaling"] = int(field.angular_scaling)
            # The native launcher accepts a caller-owned projection workspace.
            # Older checkouts use the shared kernel without this argument.
            if "projection_cache" in inspect.signature(cell_launch).parameters:
                from soromox.execution.warp.gvs.cell import CellProjection

                arrays["projection_cache"] = wp.empty(
                    batch_size * operands.num_segments * operands.num_cells,
                    dtype=CellProjection,
                    device=device,
                )
            if "derivative_cache" in inspect.signature(cell_launch).parameters:
                arrays["derivative_cache"] = wp.empty(
                    (
                        batch_size * operands.num_segments * operands.num_cells,
                        field.kinds.shape[1],
                        6,
                    ),
                    dtype=wp.float64,
                    device=device,
                )
        cell_args = {
            name: arrays[name] for name in inspect.signature(cell_launch).parameters
        }
        chain_args = {
            name: arrays[name]
            for name in inspect.signature(
                launch_homogeneous_persistent_chain
            ).parameters
        }

        def evaluate(
            cell_launch=cell_launch, cell_args=cell_args, chain_args=chain_args
        ):
            cell_launch(**cell_args)
            launch_homogeneous_persistent_chain(**chain_args)

        operations = [(f"warp_{label}_batch{batch_size}", evaluate)]
        if profile_cells:
            operations.append(
                (
                    f"warp_cell_{label}_batch{batch_size}",
                    lambda cell_launch=cell_launch, cell_args=cell_args: cell_launch(
                        **cell_args
                    ),
                )
            )
        if column_reference:
            reference_cell = operations[-1][1] if profile_cells else None
            if not profile_cells:
                raise ValueError("column_reference requires profile_cells")
            if field is not None:
                from soromox.execution.warp.gvs.cell import (
                    GVSCellTermsData,
                    homogeneous_parameterized_cell_terms_kernel,
                )

                data = GVSCellTermsData()
                for name in (
                    "q_link",
                    "qd_link",
                    "reference_z1",
                    "reference_z2",
                    "segment_lengths",
                    "cell_widths",
                    "adjoint",
                    "tangent_local",
                    "link_velocity",
                    "step_velocity",
                    "tangent_velocity_dot",
                ):
                    setattr(data, name, arrays[name])
                for name in (
                    "kinds",
                    "coordinates",
                    "basis",
                    "weights",
                    "starts",
                    "angular_scaling",
                ):
                    setattr(data.strain, name, arrays[name])

                def reference_cell(data=data, device=device):
                    wp.launch(
                        homogeneous_parameterized_cell_terms_kernel,
                        dim=(
                            data.q_link.shape[0] * data.strain.starts.shape[1],
                            max(6, data.q_link.shape[1]),
                        ),
                        inputs=[data],
                        device=device,
                    )

            def reference_chain(reference_cell=reference_cell, chain_args=chain_args):
                reference_cell()
                launch_homogeneous_persistent_chain(**chain_args)

            operations.extend(
                [
                    (f"warp_column_graph_batch{batch_size}", reference_chain),
                    (f"warp_column_cell_graph_batch{batch_size}", reference_cell),
                ]
            )
        if device.is_cpu:
            with wp.ScopedDevice(device):
                if profile_cells:
                    operations.append(
                        (
                            f"warp_chain_{label}_batch{batch_size}",
                            lambda chain_args=chain_args: (
                                launch_homogeneous_persistent_chain(**chain_args)
                            ),
                        )
                    )
                samples = {key: [] for key, _ in operations}
                for _, operation in operations:
                    operation()
                    for name in names[5:]:
                        np.testing.assert_allclose(
                            arrays[name].numpy(),
                            values[name],
                            rtol=3e-8,
                            atol=3e-9,
                            equal_nan=False,
                        )
                for _, operation in operations:
                    for _ in range(4):
                        operation()
                for repeat in range(repetitions):
                    ordered = operations if repeat % 2 == 0 else operations[::-1]
                    for key, operation in ordered:
                        start = time.perf_counter_ns()
                        for _ in range(10):
                            operation()
                        samples[key].append((time.perf_counter_ns() - start) / 1e6 / 10)
        else:
            captures = {}
            with wp.ScopedDevice(device):
                for key, operation in operations:
                    operation()
                    wp.synchronize_device(device)
                    for name in names[5:]:
                        np.testing.assert_allclose(
                            arrays[name].numpy(),
                            values[name],
                            rtol=3e-8,
                            atol=3e-9,
                            equal_nan=False,
                        )
                    with wp.ScopedCapture(device=device) as capture:
                        for _ in range(20):
                            operation()
                    captures[key] = capture.graph
                    for _ in range(5):
                        wp.capture_launch(capture.graph)
                wp.synchronize_device(device)
                start, end = (
                    wp.Event(device, enable_timing=True),
                    wp.Event(device, enable_timing=True),
                )
                samples = {key: [] for key in captures}
                # Interleave strategies to limit clock/temperature drift in comparisons.
                for repeat in range(repetitions):
                    keys = list(captures)
                    if repeat % 2:
                        keys.reverse()
                    for key in keys:
                        wp.record_event(start)
                        wp.capture_launch(captures[key])
                        wp.record_event(end)
                        samples[key].append(wp.get_event_elapsed_time(start, end) / 20)
        for key, sample in samples.items():
            timings[key + "_ms"] = float(np.median(sample))
            print(operands.num_segments, key, timings[key + "_ms"], flush=True)
        key = f"warp_{label}_batch{batch_size}"
        actual = [
            arrays[name].numpy() for name in ("inertia", "coriolis_qd", "gravity_force")
        ]
        expected = model.dynamics_terms(q_batch, qd_batch, backend="jax")
        for a, e in zip(actual, expected, strict=True):
            np.testing.assert_allclose(
                a, np.asarray(e), rtol=3e-8, atol=3e-9, equal_nan=False
            )
        outputs[key] = np.concatenate([a.reshape(-1) for a in actual])
    return timings, outputs


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output_prefix")
parser.add_argument("--canonical-material", action="store_true")
parser.add_argument("--warp", action="store_true")
parser.add_argument(
    "--native-cpu",
    action="store_true",
    help="Time resident native CPU cell/chain launches separately from JAX dispatch",
)
parser.add_argument(
    "--strain", choices=("linear", "sigmoid", "gaussian", "mixed"), default="linear"
)
parser.add_argument("--segments", type=int, nargs="+", default=[1, 4])
parser.add_argument("--repetitions", type=int, default=500)
parser.add_argument("--quadrature-points", type=int, default=5)
parser.add_argument("--linear-order", type=int, default=1)
parser.add_argument("--skip-derivatives", action="store_true")
parser.add_argument(
    "--profile", action="store_true", help="Include JAX component timings"
)
parser.add_argument("--queries", nargs="+", help="Measure only these named queries")
parser.add_argument(
    "--native-graph",
    action="store_true",
    help="Also time native CUDA cell/chain graphs with device events",
)
parser.add_argument(
    "--native-batch-sizes",
    type=int,
    nargs="+",
    default=[1, 32],
    help="State batch sizes for native measurements",
)
parser.add_argument(
    "--native-cell-profile",
    action="store_true",
    help="Also time cell kernels separately in native CUDA graphs or CPU launches",
)
parser.add_argument(
    "--native-column-reference",
    action="store_true",
    help="Compare shared CUDA preparation with the per-column reference kernel",
)
args = parser.parse_args()
if args.native_cpu and (args.native_graph or args.native_column_reference):
    parser.error("--native-cpu cannot be combined with CUDA graph/reference timing")
if args.native_column_reference and not args.native_cell_profile:
    parser.error("--native-column-reference requires --native-cell-profile")
if any(size < 1 for size in args.native_batch_sizes):
    parser.error("native batch sizes must be positive")
if args.repetitions < 1 or any(count < 1 for count in args.segments):
    parser.error("segment counts and repetitions must be positive")
if args.quadrature_points < 1 or args.linear_order < 0:
    parser.error("quadrature points must be positive and linear order nonnegative")
canonical_material = args.canonical_material or args.strain != "linear"
if canonical_material:
    from soromox.systems import IsotropicMaterial

    material_options = {
        "material": IsotropicMaterial(
            young_modulus=2e3, shear_modulus=1e3, material_damping_coefficient=0.01
        )
    }
else:
    material_options = {
        "young_modulus": 2e3,
        "shear_modulus": 1e3,
        "material_damping_coefficient": 0.01,
    }
results = {}
values = {}
strain_options = {
    "basis": StrainBasisSpec(
        type="legendre",
        strain_selector=("kappa_y", "kappa_z"),
        basis_order=args.linear_order,
    )
}
if args.strain != "linear":
    from soromox.systems import (
        FixedBasisStrainParameterization,
        GaussianPulseStrainParameterization,
        SigmoidStrainParameterization,
        SumStrainParameterization,
    )

    parameterization = {
        "sigmoid": SigmoidStrainParameterization(components=("kappa_y", "kappa_z")),
        "gaussian": GaussianPulseStrainParameterization(
            components=("kappa_y", "kappa_z")
        ),
        "mixed": SumStrainParameterization(
            FixedBasisStrainParameterization(
                family="legendre", components=("kappa_y",), order=args.linear_order
            ),
            SigmoidStrainParameterization(components=("kappa_z",)),
        ),
    }[args.strain]
    strain_options = {"strain_parameterization": parameterization}
for count in args.segments:
    segments = [
        GVSSegment(
            link=LinkSpec.circular(
                length=0.2,
                radius=0.02,
                density=1000.0,
                reference_strain=[0, 0, 0, 1, 0, 0],
                **material_options,
            ),
            joint=JointSpec(type="fixed"),
            **strain_options,
            num_gauss_points=args.quadrature_points,
        )
        for _ in range(count)
    ]
    start = time.perf_counter()
    model = GVS.from_segments(segments, backend="jax")
    results[f"{count}/construction_ms"] = 1e3 * (time.perf_counter() - start)
    q = jnp.linspace(-0.1, 0.2, model.num_coordinates)
    if args.strain != "linear":
        # Nonzero amplitudes/slopes keep the shape coordinates observable.
        local_q = (
            [*np.linspace(0.15, -0.08, args.linear_order + 1), 0.2, 3.0, 0.4]
            if args.strain == "mixed"
            else [0.15, 3.0, 0.4, 0.2, 4.0, 0.6]
        )
        q = jnp.tile(jnp.asarray(local_q), count)
    results[f"{count}/coordinates"] = model.num_coordinates
    results[f"{count}/quadrature_points_per_segment"] = args.quadrature_points
    results[f"{count}/configuration"] = np.asarray(q).tolist()
    v = jnp.linspace(0.01, -0.02, model.num_velocities)
    y = model.pack_state(q, v)
    direction = jnp.ones_like(y) * 0.1

    def fd(y, model=model):
        return model.forward_dynamics(0.0, y)

    queries = {
        "pose": (
            jax.jit(lambda q, model=model: model.forward_kinematics(q, model.length)),
            q,
        ),
        "dynamics": (jax.jit(fd), y),
        "public_dynamics": (fd, y),
        "batch32": (jax.jit(jax.vmap(fd)), jnp.broadcast_to(y, (32, y.size))),
    }
    if args.profile:
        from soromox.systems.gvs import _dynamics, _kinematics

        def flatten(value):
            return jnp.concatenate([x.reshape(-1) for x in jax.tree.leaves(value)])

        queries.update(
            prepare=(
                jax.jit(
                    lambda y, m=model: flatten(
                        _dynamics._prepare(
                            m, y[: m.num_coordinates], y[m.num_coordinates :]
                        )
                    )
                ),
                y,
            ),
            general_pose=(
                jax.jit(lambda q, m=model: _kinematics.pose(m, q, m.length)),
                q,
            ),
            pose_dynamic_s=(
                jax.jit(lambda qs, m=model: m.forward_kinematics(qs[:-1], qs[-1])),
                jnp.concatenate((q, jnp.atleast_1d(model.length))),
            ),
            pose_dynamic_s_interior=(
                jax.jit(lambda qs, m=model: m.forward_kinematics(qs[:-1], qs[-1])),
                jnp.concatenate((q, jnp.atleast_1d(0.73 * model.length))),
            ),
            pose_dynamic_s_batch32=(
                jax.jit(
                    lambda qs, m=model: m.forward_kinematics_abscissa_batched(
                        qs[:-32], qs[-32:]
                    )
                ),
                jnp.concatenate(
                    (q, jnp.linspace(0.03 * model.length, model.length, 32))
                ),
            ),
            pose_dynamic_s_q_jvp=(
                jax.jit(
                    lambda qs, m=model: jax.jvp(
                        lambda coordinates: m.forward_kinematics(coordinates, qs[-1]),
                        (qs[:-1],),
                        (jnp.ones_like(qs[:-1]) * 0.1,),
                    )[1]
                ),
                jnp.concatenate((q, jnp.atleast_1d(model.length))),
            ),
            pose_dynamic_s_s_jvp=(
                jax.jit(
                    lambda qs, m=model: jax.jvp(
                        lambda s: m.forward_kinematics(qs[:-1], s),
                        (qs[-1],),
                        (jnp.ones_like(qs[-1]),),
                    )[1]
                ),
                jnp.concatenate((q, jnp.atleast_1d(model.length))),
            ),
            pose_interior=(
                jax.jit(lambda q, m=model: m.forward_kinematics(q, 0.73 * m.length)),
                q,
            ),
            pose_q_jvp=(
                jax.jit(
                    lambda q, m=model: jax.jvp(
                        lambda q: m.forward_kinematics(q, m.length),
                        (q,),
                        (jnp.ones_like(q) * 0.1,),
                    )[1]
                ),
                q,
            ),
            pose_s_jvp=(
                jax.jit(
                    lambda q, m=model: jax.jvp(
                        lambda s: m.forward_kinematics(q, s),
                        (m.length,),
                        (jnp.ones_like(m.length),),
                    )[1]
                ),
                q,
            ),
            elastic=(jax.jit(lambda q, m=model: m.elastic_force(q)), q),
            damping=(jax.jit(lambda q, m=model: m.damping_matrix(q)), q),
            terms=(
                jax.jit(
                    lambda y, m=model: flatten(
                        m.dynamics_terms(
                            y[: m.num_coordinates],
                            y[m.num_coordinates :],
                            backend="jax",
                        )
                    )
                ),
                y,
            ),
            terms_batch32=(
                jax.jit(
                    jax.vmap(
                        lambda y, m=model: flatten(
                            m.dynamics_terms(
                                y[: m.num_coordinates],
                                y[m.num_coordinates :],
                                backend="jax",
                            )
                        )
                    )
                ),
                jnp.broadcast_to(y, (32, y.size)),
            ),
        )
    if args.warp:
        from soromox.execution.warp.gvs.executor import execute_dynamics_terms
        from soromox.execution.warp.gvs.kinematics_executor import execute_kinematics
        from soromox.execution.warp.gvs.operands import (
            GVSKinematicsOperands,
            GVSOperands,
        )

        block_dim = 128 if jax.default_backend() == "gpu" else 1
        operands = GVSOperands.from_model(model, block_dim=block_dim)

        def native_terms(state, operands=operands, size=y.size, dofs=q.size):
            state = state.reshape(-1, size)
            terms = execute_dynamics_terms(operands, state[:, :dofs], state[:, dofs:])
            return jnp.concatenate([term.reshape(-1) for term in terms])

        native = jax.jit(native_terms)
        queries["warp_terms"] = native, y
        queries["warp_batch32"] = native, jnp.broadcast_to(y, (32, y.size))

        def jax_terms(state, model=model, size=y.size, dofs=q.size):
            state = state.reshape(-1, size)
            terms = model.dynamics_terms(
                state[:, :dofs], state[:, dofs:], backend="jax"
            )
            return jnp.concatenate([term.reshape(-1) for term in terms])

        queries["jax_terms"] = jax.jit(jax_terms), y
        queries["jax_terms_batch32"] = (
            jax.jit(jax_terms),
            jnp.broadcast_to(y, (32, y.size)),
        )
        kinematics_operands = GVSKinematicsOperands.from_model(
            model, block_dim=block_dim
        )
        samples = jnp.array([0.23, 0.61, 1.0]) * model.length
        for operation in ("pose", "both"):

            def native_kinematics(
                state,
                operands=kinematics_operands,
                operation=operation,
                samples=samples,
                dofs=q.size,
                size=y.size,
            ):
                configurations = state.reshape(-1, size)[:, :dofs]
                abscissae = jnp.broadcast_to(samples, (configurations.shape[0], 3))
                result = execute_kinematics(
                    operands, configurations, abscissae, operation
                )
                if isinstance(result, tuple):
                    return jnp.concatenate([value.reshape(-1) for value in result])
                return result.reshape(-1)

            native_kinematics = jax.jit(native_kinematics)
            queries[f"warp_{operation}"] = native_kinematics, y
            queries[f"warp_{operation}_batch32"] = (
                native_kinematics,
                jnp.broadcast_to(y, (32, y.size)),
            )
    for mode in () if args.skip_derivatives else (False, True):
        with custom_jvp_mode(mode):
            queries[f"jvp_{mode}"] = (
                jax.jit(
                    lambda y, fd=fd, direction=direction: jax.jvp(
                        fd, (y,), (direction,)
                    )[1]
                ),
                y,
            )
            queries[f"vjp_{mode}"] = (
                jax.jit(
                    lambda y, fd=fd, direction=direction: jax.vjp(fd, y)[1](direction)[
                        0
                    ]
                ),
                y,
            )
            for name in (f"jvp_{mode}", f"vjp_{mode}"):
                fn, arg = queries[name]
                print(f"Compiling {args.strain}, {count} segments, {name}", flush=True)
                fn(arg).block_until_ready()
    if args.queries:
        unknown = set(args.queries) - queries.keys()
        if unknown:
            raise ValueError(f"Unknown queries: {sorted(unknown)}")
        queries = {name: queries[name] for name in args.queries}
    for name, (fn, arg) in queries.items():
        if hasattr(fn, "lower"):
            start = time.perf_counter()
            compiled = fn.lower(arg).compile()
            results[f"{count}/{name}_lower_compile_ms"] = 1e3 * (
                time.perf_counter() - start
            )
            results[f"{count}/{name}_cost"] = compiled.cost_analysis()
        for _ in range(5):
            result = fn(arg).block_until_ready()
        timings = []
        for _ in range(args.repetitions):
            start = time.perf_counter_ns()
            fn(arg).block_until_ready()
            timings.append((time.perf_counter_ns() - start) / 1e6)
        results[f"{count}/{name}_ms"] = float(np.median(timings))
        values[f"{count}/{name}"] = np.asarray(result)
        if not np.all(np.isfinite(values[f"{count}/{name}"])):
            raise ValueError(f"Non-finite benchmark output: {count}/{name}")
        print(count, name, results[f"{count}/{name}_ms"], flush=True)
    if args.warp:
        for native_name, reference_name in (
            ("warp_terms", "jax_terms"),
            ("warp_batch32", "jax_terms_batch32"),
        ):
            if (
                f"{count}/{native_name}" not in values
                or f"{count}/{reference_name}" not in values
            ):
                continue
            np.testing.assert_allclose(
                values[f"{count}/{native_name}"],
                values[f"{count}/{reference_name}"],
                rtol=3e-8,
                atol=3e-9,
            )
    for product in () if args.skip_derivatives else ("jvp", "vjp"):
        if (
            f"{count}/{product}_True" not in values
            or f"{count}/{product}_False" not in values
        ):
            continue
        np.testing.assert_allclose(
            values[f"{count}/{product}_True"],
            values[f"{count}/{product}_False"],
            rtol=3e-6,
            atol=3e-7,
        )
    if args.native_graph or args.native_cpu:
        graph_timings, graph_outputs = native_execution_times(
            model,
            q,
            v,
            args.repetitions,
            batch_sizes=args.native_batch_sizes,
            profile_cells=args.native_cell_profile,
            column_reference=args.native_column_reference,
            device_alias="cpu" if args.native_cpu else "cuda:0",
        )
        results.update(
            {f"{count}/{key}": value for key, value in graph_timings.items()}
        )
        values.update({f"{count}/{key}": value for key, value in graph_outputs.items()})
    # Preserve completed model sizes if a later compilation is interrupted.
    results["settings"] = vars(args)
    Path(args.output_prefix + ".json").write_text(json.dumps(results, indent=2))
    np.savez(args.output_prefix + ".npz", **values)
results["settings"] = vars(args)
Path(args.output_prefix + ".json").write_text(json.dumps(results, indent=2))
np.savez(args.output_prefix + ".npz", **values)
