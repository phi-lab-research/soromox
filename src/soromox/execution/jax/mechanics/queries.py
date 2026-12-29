"""Instantaneous kinematics and mechanics for open kinematic trees."""

from dataclasses import replace

import jax
import jax.numpy as jnp
from jax import Array

from .... import model as sm
from ... import mechanics as mech
from ...arrays import Parameters, State
from ...integration.fixed import FixedStepIntegrator
from ...mechanics import layout, traversal
from ...mechanics.blocks import BlockSchedule, elimination_schedule
from ...mechanics.coupling import JointCoupling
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
from ..operands import map_worlds
from ..status import make_status
from .assembly import assemble, mass_path
from .dense import eval_forward_dynamics
from .dynamics_terms import eval_dynamics_term
from .kinematics import sample_frames
from .recursive import eval_recursive_dynamics
from .strain import sample_strain

jax.tree_util.register_dataclass(mech.DynamicsTerms)
_Result = Array | mech.DynamicsTerms[Array]


def _one(
    dynamics: layout.Dynamics | None,
    name: str,
    target: traversal.Traversal | None,
    packed_params: Array,
    q: Array,
    v: Array,
    data: Array,
    coordinates: Array,
    schedule: BlockSchedule | None,
    dt: float,
    coupling: JointCoupling | None,
) -> tuple[_Result, Array]:
    """Evaluate a mechanical query in one world.

    Args:
        dynamics: Dynamics layout for the batch.
        name: Validated mechanical query.
        target: Moving reference for frame queries, otherwise None.
        packed_params: Physical fields in traversal order.
        q: Generalized configuration of shape ``(nq,)``.
        v: Velocity of shape ``(nv,)``.
        data: Prescribed force or acceleration.
        coordinates: Endpoint coordinates for the current world.
        schedule: Static block partition for recursive dynamics and inertia products.
        dt: Implicit interval in seconds or zero for ordinary queries.
        coupling: Nonlocal joint loads, if present.

    Returns:
        Query value in runtime precision and a scalar integer status code.
        A failed result has NaNs in every component.
    """
    code = jnp.asarray(StatusCode.OK, dtype=jnp.int32)
    result: _Result
    if target is not None:
        indices = target.dof_indices
        if indices is not None:
            # A free root stores one extra quaternion coordinate before column zero.
            if indices.size and q.size != v.size:
                q = jnp.concatenate((q[:1], q[1:][indices]))
            else:
                q = q[indices]
        result, valid = sample_frames(
            target, packed_params, q, coordinates, name == "jacobian"
        )
        if indices is not None and name == "jacobian":
            full = jnp.zeros((*result.shape[:-1], v.size), dtype=result.dtype)
            result = full.at[..., indices].set(result)
        valid &= jnp.isfinite(q).all()
    elif name in DERIVED_MATRICES or name in FORCE_COMPONENTS or name in ENERGIES:
        assert dynamics is not None
        result, valid = eval_dynamics_term(
            dynamics, name, packed_params, q, v, coordinates
        )
    else:
        assert dynamics is not None
        if schedule is not None:
            return eval_recursive_dynamics(
                dynamics,
                schedule,
                packed_params,
                q,
                v,
                name=name,
                generalized_input=data,
                coordinates=coordinates,
                dt=dt,
                coupling=coupling,
            )
        if name == "static_residual":
            v = jnp.zeros_like(v)
        terms, valid = assemble(dynamics, name, packed_params, q, v, coordinates, dt=dt)
        if name == "static_residual":
            result = terms.gravity_force + terms.passive_force
        elif name in mech.TERM_NAMES:
            result = getattr(terms, name)
        elif name == "dynamics_terms":
            result = terms
        elif name == "forward_dynamics":
            valid &= jnp.isfinite(data).all()
            result, singular = eval_forward_dynamics(terms, data)
            code = jnp.where(singular, int(StatusCode.SINGULAR), 0)
        else:
            raise UnsupportedQueryError(f"Unknown mechanical query: {name}")
    for leaf in jax.tree_util.tree_leaves(result):
        valid &= (code != 0) | jnp.isfinite(leaf).all()
    code = jnp.where(valid, code, int(StatusCode.INVALID_INPUT))
    return jax.tree_util.tree_map(
        lambda x: jnp.where(code == 0, x, jnp.nan), result
    ), code


def resolve(runtime: ModelRuntime, name: str) -> Query:
    """Build a mapped operation without compiling it.

    Args:
        runtime: Runtime prepared on a JAX device.
        name: Resolved query.

    Returns:
        Callable yielding a native value and status.
    """
    model = runtime.models[0]
    dynamics = (
        None if name in mech.KINEMATICS else layout.dynamics(model, runtime.num_worlds)
    )

    schedule = None
    if name in EFFORT_QUERIES or (
        name == "forward_dynamics" and runtime.forward_dynamics_solver == "recursive"
    ):
        assert dynamics is not None
        schedule = elimination_schedule(mass_path(dynamics))

    def evaluate(
        params: Parameters,
        state: State,
        *,
        target: sm.Frame | None = None,
        generalized_input: Array | None = None,
        implicit_step: FixedStepIntegrator | None = None,
        workspace: object | None = None,
        out: object | None = None,
        status: Status | None = None,
    ) -> tuple[_Result, Status]:
        """Validate operands and map the query across homogeneous worlds.

        Args:
            params: Physical leaves with one shared row or one row per world.
            state: Independent configurations and velocities on the runtime device.
            target: Frame selection for kinematics.
            generalized_input: Validated external force or prescribed acceleration.
            implicit_step: Bound method for implicit passive forces, otherwise None.
            workspace: Must be None on JAX.
            out: Must be None on JAX.
            status: Must be None on JAX.

        Returns:
            A JAX array or DynamicsTerms with a leading world axis and diagnostics in world order.

        Raises:
            ValueError: If the device or world dimensions are incompatible.
            UnsupportedQueryError: If caller storage is requested on JAX.
        """
        if workspace is not None or out is not None or status is not None:
            raise UnsupportedQueryError(
                "JAX does not support workspace, out or status buffers"
            )
        if name == "strain":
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
            return result, make_status(codes, OPERATION_IDS[name])
        mount = None
        if dynamics is None:
            assert target is not None
            mount = traversal.kinematics(model, runtime.num_worlds, target).compact()
            path = mount
        else:
            path = dynamics.path
        values = [params._leaves[k] for k in path.fields]
        coordinates = runtime._ops.array(runtime, path.coordinates)
        varying_modes = len(path.strain_basis.samples) > 1
        if varying_modes:
            values.append(runtime._ops.array(runtime, path.strain_basis.samples))
        data = (
            jnp.zeros(
                (1, model.num_generalized_velocities),
                dtype=runtime.dtype,
                device=runtime.device,
            )
            if generalized_input is None
            else generalized_input
        )

        dt = implicit_step.dt if implicit_step else 0.0
        coupling = implicit_step._joint_coupling(model) if implicit_step else None

        def one(
            q: Array, v: Array, operand: Array, endpoints: Array, *leaves: Array
        ) -> tuple[_Result, Array]:
            """Pack the physical fields selected by the world map.

            Args:
                q: One configuration vector.
                v: One generalized velocity vector.
                operand: Applied load or acceleration for this world.
                endpoints: Material coordinates in the current world.
                *leaves: Physical fields and attachment coordinates in model order.

            Returns:
                One query value and scalar failure code.
            """
            local_dynamics, local_mount = dynamics, mount
            if varying_modes:
                samples = leaves[-1]
                leaves = leaves[:-1]
                local_path = replace(
                    path, strain_basis=replace(path.strain_basis, samples=samples[None])
                )
                if dynamics is None:
                    local_mount = local_path
                else:
                    local_dynamics = replace(dynamics, path=local_path)
            if coupling is not None:
                local_dynamics = replace(
                    local_dynamics, impedance=coupling.local_impedance
                )
            packed_params = jnp.concatenate([jnp.ravel(x) for x in leaves])
            return _one(
                local_dynamics,
                name,
                local_mount,
                packed_params,
                q,
                v,
                operand,
                endpoints,
                schedule,
                dt,
                coupling,
            )

        result, code = map_worlds(
            one, runtime.num_worlds, state.q, state.v, data, coordinates, *values
        )
        return result, make_status(code, OPERATION_IDS[name])

    return mech.bind(runtime, name, evaluate)
