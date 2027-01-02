"""Instantaneous kinematics and mechanics for open kinematic trees."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .... import model as sm
from ... import mechanics as mech
from ...arrays import Parameters, State
from ...constraints import InitialConstraintResponse
from ...integration.fixed import FixedStepIntegrator
from ...mechanics import layout, traversal
from ...mechanics.blocks import BlockSchedule, elimination_schedule
from ...mechanics.coordinate_impedance import CoordinateImpedanceDecomposition
from ...mechanics.queries import (
    DERIVED_MATRICES,
    EFFORT_QUERIES,
    ENERGIES,
    FORCE_COMPONENTS,
)
from ...mechanics.strain import strain_map
from ...queries import Query, UnsupportedQueryError
from ...runtime import ModelRuntime
from ...status import OPERATION_IDS, Status, StatusCode
from ..devices import primary_device
from ..operands import map_worlds, partition_worlds
from ..status import make_status
from .assembly import assemble
from .dense import eval_forward_dynamics, solve_inertia
from .dynamics_terms import eval_dynamics_term
from .inertia import DenseInertia, RecursiveInertia
from .kinematics import frame_motion_columns, sample_frames
from .recursive import eval_recursive_dynamics
from .strain import sample_strain

jax.tree_util.register_dataclass(mech.DynamicsTerms)
_Result = (
    Array | tuple[Array, RecursiveInertia | DenseInertia] | mech.DynamicsTerms[Array]
)


def _evaluate_world(
    dynamics_layout: layout.DynamicsLayout | None,
    query_name: str,
    frame_traversal: traversal.Traversal | None,
    packed_params: Array,
    q: Array,
    v: Array,
    generalized_operand: Array,
    reference_abscissas: Array,
    block_schedule: BlockSchedule | None,
    dt: float,
    impedance_decomposition: CoordinateImpedanceDecomposition | None,
    include_pose: bool = False,
    include_bias: bool = False,
    solve_additional_loads: Array | None = None,
    physical_inertia: DenseInertia | RecursiveInertia | None = None,
    retain_inertia: bool = False,
    assemble_composite_inertia: bool = False,
) -> tuple[_Result, Array]:
    """Evaluate a mechanical query in one world.

    Args:
        dynamics_layout: Dynamics layout for the batch.
        query_name: Validated mechanical query.
        frame_traversal: Moving reference for frame queries, otherwise None.
        packed_params: Physical fields in traversal order.
        q: Generalized configuration of shape ``(nq,)``.
        v: Velocity of shape ``(nv,)``.
        generalized_operand: Prescribed force or acceleration.
        reference_abscissas: Endpoint coordinates for the current world.
        block_schedule: Static block partition for recursive dynamics and inertia products.
        dt: Implicit interval in seconds or zero for ordinary queries.
        impedance_decomposition: Coupled coordinate loads, if present.
        include_pose: Retain the primal transform when computing a constraint Jacobian.
        include_bias: Include frame convective acceleration with a Jacobian.
        solve_additional_loads: Solve columns after the first when true or None. False returns zeros for those columns.
        physical_inertia: Previously projected physical matrix or local kinetic blocks.
        retain_inertia: Return inertia alongside the physical response.
        assemble_composite_inertia: Assemble dense dynamics from uniform spatial blocks.

    Returns:
        Query value in runtime precision and a scalar integer status code.
        A failed result has NaNs in every component.
    """
    code = jnp.asarray(StatusCode.OK, dtype=jnp.int32)
    result: _Result
    if frame_traversal is not None:
        indices = frame_traversal.dof_indices
        if indices is not None:
            # A free root stores one extra quaternion coordinate before column zero.
            if indices.size and q.size != v.size:
                q = jnp.concatenate((q[:1], q[1:][indices]))
            else:
                q = q[indices]
        if include_bias:
            pose, columns, bias, valid = frame_motion_columns(
                frame_traversal,
                packed_params,
                q,
                reference_abscissas,
                v if indices is None else v[indices],
            )
            pose, columns, bias = pose[0], columns[0], bias[0]
        else:
            pose, columns, valid = sample_frames(
                frame_traversal,
                packed_params,
                q,
                reference_abscissas,
                query_name == "jacobian",
            )
        if columns is None:
            result = pose
        else:
            if indices is not None:
                full = jnp.zeros((*columns.shape[:-1], v.size), dtype=columns.dtype)
                columns = full.at[..., indices].set(columns)
            result = (pose, columns) if include_pose else columns
            if include_bias:
                result = (pose, columns, bias)
        valid &= jnp.isfinite(q).all()
    elif (
        query_name in DERIVED_MATRICES
        or query_name in FORCE_COMPONENTS
        or query_name in ENERGIES
    ):
        assert dynamics_layout is not None
        result, valid = eval_dynamics_term(
            dynamics_layout, query_name, packed_params, q, v, reference_abscissas
        )
    else:
        assert dynamics_layout is not None
        if block_schedule is not None:
            return eval_recursive_dynamics(
                dynamics_layout,
                block_schedule,
                packed_params,
                q,
                v,
                name=query_name,
                assemble_composite_inertia=assemble_composite_inertia,
                solve_additional_loads=solve_additional_loads,
                physical_inertia=physical_inertia,
                retain_inertia=retain_inertia,
                generalized_input=generalized_operand,
                reference_abscissas=reference_abscissas,
                dt=dt,
                impedance_decomposition=impedance_decomposition,
            )
        if query_name == "static_residual":
            v = jnp.zeros_like(v)
        terms, valid = assemble(
            dynamics_layout,
            "inertia_matrix" if query_name == "inertia_response" else query_name,
            packed_params,
            q,
            v,
            reference_abscissas,
            dt=dt,
            physical_inertia=physical_inertia,
            retain_inertia=retain_inertia,
        )
        if query_name == "static_residual":
            result = terms.gravity_force + terms.passive_force
        elif query_name in mech.TERM_NAMES:
            result = getattr(terms, query_name)
        elif query_name == "dynamics_terms":
            result = terms
        elif query_name == "inertia_response":
            valid &= jnp.isfinite(generalized_operand).all()
            result, singular = solve_inertia(
                terms.matrix if retain_inertia else terms.inertia_matrix,
                generalized_operand.T,
            )
            if retain_inertia:
                result = (result, terms)
            code = jnp.where(singular, int(StatusCode.SINGULAR), 0)
        elif query_name == "forward_dynamics":
            valid &= jnp.isfinite(generalized_operand).all()
            result, singular = eval_forward_dynamics(
                terms, generalized_operand, solve_additional_loads
            )
            code = jnp.where(singular, int(StatusCode.SINGULAR), 0)
        else:
            raise UnsupportedQueryError(f"Unknown mechanical query: {query_name}")
    for leaf in jax.tree_util.tree_leaves(result):
        valid &= (code != 0) | jnp.isfinite(leaf).all()
    code = jnp.where(valid, code, int(StatusCode.INVALID_INPUT))
    return jax.tree_util.tree_map(
        lambda x: jnp.where(code == 0, x, jnp.nan), result
    ), code


def resolve(runtime: ModelRuntime, query_name: str) -> Query:
    """Build a mapped operation without compiling it.

    Args:
        runtime: Runtime prepared on a JAX device.
        query_name: Resolved query.

    Returns:
        Callable yielding a native value and status.
    """
    model = runtime.models[0]
    dynamics_layout = (
        None
        if query_name in mech.KINEMATICS
        else layout.build_dynamics_layout(model, runtime.num_worlds)
    )

    composite_schedule = None
    if (
        query_name == "forward_dynamics"
        and runtime.forward_dynamics_solver == "dense"
        and (
            primary_device(runtime.device).platform == "cpu"
            or (
                runtime.dtype == "float64"
                and any(
                    group.variable
                    for group in dynamics_layout.mass_traversal.motion_groups.strain
                )
            )
        )
        and not dynamics_layout.supports_planar_inertia
    ):
        # Uniform spatial chains contract local columns without full site maps
        # or padding. On GPU the repeated variable strain sites benefit
        # from this reuse. Keep the direct FP32 projection order on GPU.
        chain = elimination_schedule(dynamics_layout.mass_traversal)
        blocks = chain.blocks
        if (
            chain.levels is None
            and len(blocks) > 1
            and np.all(blocks[:, 1] - blocks[:, 0] == chain.width)
        ):
            composite_schedule = chain
    block_schedule = implicit_schedule = None
    if query_name in EFFORT_QUERIES or (
        query_name == "forward_dynamics"
        and runtime.forward_dynamics_solver == "recursive"
    ):
        assert dynamics_layout is not None
        block_schedule = elimination_schedule(dynamics_layout.mass_traversal)
        spans = dynamics_layout.coordinate_impedance.coupled_joint_blocks
        if spans and query_name == "forward_dynamics":
            implicit_schedule = elimination_schedule(
                dynamics_layout.mass_traversal, spans
            )

    def evaluate(
        params: Parameters,
        state: State,
        *,
        target: sm.Frame | None = None,
        generalized_input: Array | None = None,
        implicit_integrator: FixedStepIntegrator | None = None,
        workspace: object | None = None,
        out: object | None = None,
        status: Status | None = None,
        include_pose: bool = False,
        include_bias: bool = False,
        solve_additional_loads: Array | None = None,
        physical_inertia: DenseInertia | RecursiveInertia | None = None,
        projected_inertia_cache: InitialConstraintResponse | None = None,
        inertia_only: bool = False,
    ) -> tuple[_Result, Status]:
        """Validate operands and map the query across homogeneous worlds.

        Args:
            params: Physical leaves with one shared row or one row per world.
            state: Independent configurations and velocities on the runtime device.
            target: Frame selection for kinematics.
            generalized_input: Validated external force or prescribed acceleration.
            implicit_integrator: Bound method for implicit passive forces, otherwise None.
            workspace: Must be None on JAX.
            out: Must be None on JAX.
            status: Must be None on JAX.
            include_pose: Return the primal transform with the frame Jacobian.
            include_bias: Include frame convective acceleration with a Jacobian.
            solve_additional_loads: Solve columns after the first when true or None. False returns zeros for those columns.
            physical_inertia: Previously projected physical matrix or local kinetic blocks.
            projected_inertia_cache: Request physical blocks and motion columns in the next stage's layout.
            inertia_only: Solve physical load rows without evaluating a free acceleration.

        Returns:
            Query arrays, paired frame data or dynamics terms and diagnostics in world order.

        Raises:
            ValueError: If the device or world dimensions are incompatible.
            UnsupportedQueryError: If caller storage is requested on JAX.
        """
        if workspace is not None or out is not None or status is not None:
            raise UnsupportedQueryError(
                "JAX does not support workspace, out or status buffers"
            )
        if (
            isinstance(runtime.device, jax.sharding.NamedSharding)
            and runtime.num_worlds % runtime.device.mesh.size == 0
        ):
            # Eager JVPs and gradients also trace. Their inputs must divide evenly
            # across the mesh for an explicit world partition.
            params, state, generalized_input = partition_worlds(
                runtime.device, (params, state, generalized_input)
            )
        if query_name == "strain":
            assert target is not None
            link, weights = strain_map(model, target, runtime.num_worlds)
            if link.layout.spatial_discretization.normalize_rotation:
                length = params._leaves[model, link.spec, "length"]
                weights = jnp.asarray(weights, dtype=state.q.dtype)
                angular = (jnp.arange(6) < 3)[:, None]
                weights = weights / jnp.where(
                    angular, length.reshape((-1,) + (1,) * (weights.ndim - 1)), 1
                )
            result, valid = sample_strain(
                jnp.asarray(weights, dtype=state.q.dtype),
                state.q[:, link.layout.q],
                params._leaves[model, link.spec, "reference_strain"],
                runtime.num_worlds,
            )
            codes = jnp.where(valid, 0, int(StatusCode.INVALID_INPUT))
            return result, make_status(codes, OPERATION_IDS[query_name])
        frame_traversal = None
        if dynamics_layout is None:
            assert target is not None
            frame_traversal = traversal.kinematics(
                model, runtime.num_worlds, target, share_metric=True
            ).compact()
            motion_traversal = frame_traversal
        else:
            motion_traversal = dynamics_layout.motion_traversal
        values = [params._leaves[k] for k in motion_traversal.fields]
        # Let the operand device place constants. Forcing a single device
        # here breaks batching of conditional solves under Diffrax's vmap.
        reference_abscissas = jnp.asarray(
            motion_traversal.reference_abscissas, dtype=state.q.dtype
        )
        varying_modes = len(motion_traversal.strain_basis.samples) > 1
        if varying_modes:
            values.append(
                jnp.asarray(motion_traversal.strain_basis.samples, dtype=state.q.dtype)
            )
        generalized_operand = (
            jnp.zeros(
                (1, model.num_generalized_velocities),
                dtype=runtime.dtype,
            )
            if generalized_input is None
            else generalized_input
        )

        if query_name == "forward_dynamics" and implicit_integrator is None:
            assert dynamics_layout is not None
            dynamics_layout.validate_inertia_rank(model.num_generalized_velocities)
        dt = implicit_integrator.dt if implicit_integrator else 0.0
        impedance_decomposition = (
            implicit_integrator._impedance_decomposition(model)
            if implicit_integrator
            else None
        )

        # Match the compressed motion columns across projection and dynamics.
        # Projection uses the same grouping but always solves at dt = 0.
        assemble_composite_inertia = (
            composite_schedule is not None
            and physical_inertia is None
            and projected_inertia_cache is None
            and not (dt and len(dynamics_layout.coordinate_impedance.pairs))
        )
        schedule = composite_schedule if assemble_composite_inertia else block_schedule
        if implicit_schedule is not None and (
            implicit_integrator is not None
            or (
                projected_inertia_cache is not None
                and projected_inertia_cache.use_implicit_layout
            )
        ):
            schedule = implicit_schedule
        if physical_inertia is not None:
            values.extend(jax.tree.leaves(physical_inertia))

        def one(
            q: Array,
            v: Array,
            world_input: Array,
            world_reference_abscissas: Array,
            *leaves: Array,
        ) -> tuple[_Result, Array]:
            """Pack the physical fields selected by the world map.

            Args:
                q: One configuration vector.
                v: One generalized velocity vector.
                world_input: Applied load or acceleration for this world.
                world_reference_abscissas: Reference abscissas in the current world.
                *leaves: Physical fields and attachment coordinates in model order.

            Returns:
                One query value and scalar failure code.
            """
            local_dynamics_layout, local_frame_traversal = (
                dynamics_layout,
                frame_traversal,
            )
            accepted = None
            if physical_inertia is not None:
                structure = jax.tree.structure(physical_inertia)
                accepted = structure.unflatten(leaves[-structure.num_leaves :])
                leaves = leaves[: -structure.num_leaves]
            if varying_modes:
                samples = leaves[-1]
                leaves = leaves[:-1]
                local_traversal = replace(
                    motion_traversal,
                    strain_basis=replace(
                        motion_traversal.strain_basis, samples=samples[None]
                    ),
                )
                if dynamics_layout is None:
                    local_frame_traversal = local_traversal
                else:
                    local_dynamics_layout = replace(
                        dynamics_layout, motion_traversal=local_traversal
                    )
            if impedance_decomposition is not None:
                local_dynamics_layout = replace(
                    local_dynamics_layout,
                    coordinate_impedance=impedance_decomposition.local_coordinate_impedance,
                )
            packed_params = jnp.concatenate([jnp.ravel(x) for x in leaves])
            return _evaluate_world(
                local_dynamics_layout,
                "inertia_response" if inertia_only else query_name,
                local_frame_traversal,
                packed_params,
                q,
                v,
                world_input,
                world_reference_abscissas,
                schedule,
                dt,
                impedance_decomposition,
                include_pose,
                include_bias,
                solve_additional_loads,
                accepted,
                projected_inertia_cache is not None,
                assemble_composite_inertia,
            )

        result, code = map_worlds(
            one,
            runtime.num_worlds,
            state.q,
            state.v,
            generalized_operand,
            reference_abscissas,
            *values,
        )
        return result, make_status(code, OPERATION_IDS[query_name])

    return mech.bind(runtime, query_name, evaluate)
