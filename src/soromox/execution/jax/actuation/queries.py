"""Batched virtual work for prescribed tendons and geared coordinates."""

from collections.abc import Callable

import jax.numpy as jnp
import numpy as np
from jax import Array

from ....model import Model
from ...actuation import layout
from ...actuation.queries import ActuationTerms
from ...arrays import Control, Parameters, State
from ...runtime import ModelRuntime
from ...status import OPERATION_IDS, Status
from ..status import make_status


def _columns(data: Parameters | Control, keys: tuple[tuple, ...]) -> Array:
    """Collect shared and per-world fields along the entity axis.

    Args:
        data: Runtime operands.
        keys: Parameter or command keys in layout order.

    Returns:
        One row for all shared fields or one row per world.
    """
    fields = [data._leaves[key] for key in keys]
    return jnp.stack(jnp.broadcast_arrays(*fields), axis=1)


def _project_tendons(
    plan: layout.ActuationLayout,
    params: Parameters,
    q: Array,
    coordinates: Array,
    matrix: Array,
    loads: Array | None,
) -> tuple[Array, Array, Array]:
    """Accumulate signed shortening and its virtual work at all routed nodes.

    Args:
        plan: Static channel and quadrature indices.
        params: Editable material properties.
        q: Generalized coordinates.
        coordinates: Signed displacements including geared coordinates.
        matrix: Effort projection or one accumulated force column.
        loads: Scaled efforts for direct force projection, otherwise None.

    Returns:
        Updated coordinates, projection and per-world validity.
    """
    channels, links, q_start, v_start, num_modes, normalized = plan.node_indices.T
    length = _columns(params, plan.length_keys)[:, links]
    strain = _columns(params, plan.reference_strain_keys)[:, links, :]
    basis = jnp.asarray(plan.basis, dtype=q.dtype)
    width = basis.shape[1]
    if width:
        # Padded entries have zero basis. Redirect their indices to a valid DOF.
        modes = np.arange(width)
        active = modes < num_modes[:, None]
        q_indices = np.where(active, q_start[:, None] + modes, 0)
        delta = jnp.einsum("wnk,nkj->wnj", q[:, q_indices], basis)
        if np.any(normalized):
            scale = jnp.where(normalized, 1 / length, 1)[..., None]
            delta = delta.at[..., :3].multiply(scale)
        strain = strain + delta
    weight, distance, y, z, dy, dz, direction, profile = jnp.asarray(
        plan.nodes, dtype=q.dtype
    ).T
    if plan.custom_profiles:
        columns = jnp.broadcast_to(jnp.stack((y, z, dy, dz)), (q.shape[0], 4, len(y)))
        for indices, key in plan.custom_profiles:
            count = indices.stop - indices.start
            columns = columns.at[:, :, indices].set(
                params._leaves[key][:, :count].swapaxes(1, 2)
            )
        y, z, dy, dz = columns.swapaxes(0, 1)
    zero = jnp.zeros_like(y)
    slope = jnp.stack((zero, dy, dz), axis=-1)
    offset = jnp.stack((zero, y, z), axis=-1) + (length * distance)[..., None] * slope
    if np.any(plan.nodes[:, 7]):
        local = jnp.stack((zero, y, z), -1)
        offset = jnp.where((profile == 1)[:, None], local, offset)
        slope = jnp.where((profile == 1)[:, None], slope / length[..., None], slope)
        if np.any(plan.nodes[:, 7] == 2):
            angle = z + length * distance * dy
            a, b = y * jnp.cos(angle), y * jnp.sin(angle)
            offset = jnp.where(
                (profile == 2)[:, None],
                jnp.stack((jnp.zeros_like(a), a, b), -1),
                offset,
            )
            slope = jnp.where(
                (profile == 2)[:, None],
                jnp.stack((jnp.zeros_like(a), -dy * b, dy * a), -1),
                slope,
            )
    tangent = (
        direction[:, None] * (strain[..., 3:] + jnp.cross(strain[..., :3], offset))
        + slope
    )
    size = jnp.linalg.norm(tangent, axis=-1)
    weight = -length * weight
    coordinates = coordinates.at[:, channels].add(weight * size)
    if width:
        force = (weight * direction / size)[..., None] * tangent
        wrench = jnp.concatenate((jnp.cross(offset, force), force), axis=-1)
        if np.any(normalized):
            wrench = wrench.at[..., :3].multiply(scale)
        values = jnp.einsum("wnj,nkj->wnk", wrench, basis)
        v_indices = np.where(active, v_start[:, None] + modes, 0)
        if loads is None:
            matrix = matrix.at[:, v_indices, channels[:, None]].add(values)
        else:
            # Collapse shared route loads before quadrature projection.
            if np.any(plan.projection_channels != np.arange(len(plan.channels))):
                loads = jnp.zeros_like(loads).at[:, plan.projection_channels].add(loads)
            matrix = matrix.at[:, v_indices, 0].add(values * loads[:, channels, None])
    if np.any(plan.projection_channels != np.arange(len(plan.channels))):
        coordinates = coordinates[:, plan.projection_channels]
        if loads is None:
            matrix = matrix[:, :, plan.projection_channels]
    return coordinates, matrix, jnp.all((length > 0) & (size > 0), axis=1)


def _connected(length: Array, reference: float, period: float) -> Array:
    """Check the length change modulo complete helix turns.

    Args:
        length: Current lengths in metres.
        reference: Length at declaration.
        period: Length per turn or zero for a sloped line.

    Returns:
        Boolean compatibility flags in input order.
    """
    delta = length - reference
    if period:
        delta -= jnp.round(delta / period) * period
    tolerance = max(1e-10, 8 * jnp.finfo(length.dtype).eps)
    return (length > 0) & (jnp.abs(delta) <= tolerance * jnp.maximum(length, reference))


def endpoint_status(
    runtime: ModelRuntime, length: Array, reference: float, period: float
) -> Status:
    """Report incompatible material outlets for geometry queries.

    Args:
        runtime: Query runtime.
        length: Shared or per-world link lengths.
        reference: Original length.
        period: Allowed length increment, zero for a fixed length.

    Returns:
        Per-world actuation status.
    """
    invalid = jnp.broadcast_to(
        ~_connected(length, reference, period), (runtime.num_worlds,)
    )
    return make_status(invalid, OPERATION_IDS["actuation"])


def resolve(runtime: ModelRuntime) -> Callable:
    """Bind coordinate and tendon indices before tracing.

    Args:
        runtime: Homogeneous JAX runtime.

    Returns:
        Pure evaluator over all worlds and channels.
    """
    model = runtime.models[0]
    plan = layout.actuation_layout(model)
    checks = layout.endpoint_checks(model)
    geared_channels = np.flatnonzero(plan.channels[:, layout.GEAR_INDEX] >= 0)
    position_indices = plan.channels[geared_channels, layout.COORDINATE_Q]
    velocity_indices = plan.channels[geared_channels, layout.COORDINATE_V]
    filtered = np.flatnonzero(plan.channels[:, layout.FILTER_INDEX] >= 0)

    def evaluate(
        params: Parameters,
        state: State,
        control: Control | None,
        external_force: Array | None,
        *,
        compute_efforts: bool,
    ) -> tuple[dict[Model, ActuationTerms], Status]:
        """Evaluate the instantaneous projection and optional command dynamics.

        Args:
            params: Physical fields.
            state: Configuration, velocity and actuator state.
            control: Optional command channels.
            external_force: Additional generalized force.
            compute_efforts: Apply commands, filters and effort bounds.

        Returns:
            Model results and diagnostics in world order.
        """
        q, v = state.q, state.v
        num_worlds = q.shape[0]
        coordinates = jnp.zeros((num_worlds, model.num_efforts), dtype=q.dtype)
        matrix = jnp.zeros(
            (*v.shape, 1 if compute_efforts else model.num_efforts), dtype=q.dtype
        )
        valid = jnp.ones(num_worlds, dtype=bool)
        for link, period in checks:
            valid &= _connected(
                params._leaves[model, link, "length"], link.length, period
            )
        actuator_state_dot = jnp.zeros_like(state.actuator_state)
        effort = jnp.zeros_like(coordinates)
        if compute_efforts and model.num_efforts:
            command = (
                jnp.zeros_like(coordinates)
                if control is None
                else jnp.broadcast_to(
                    _columns(control, plan.command_keys)[..., 0], coordinates.shape
                )
            )
            valid &= jnp.all(jnp.isfinite(command), axis=1)
            lower, upper, minimum, maximum = jnp.asarray(plan.limits, dtype=q.dtype).T
            effort = jnp.clip(command, lower, upper)
            if filtered.size:
                time_constant = _columns(params, plan.time_constant_keys)
                valid &= jnp.all(
                    (time_constant > 0) & jnp.isfinite(time_constant), axis=1
                )
                actuator_state_dot = (
                    effort[:, filtered] - state.actuator_state
                ) / time_constant
                effort = effort.at[:, filtered].set(state.actuator_state)
            effort = jnp.clip(effort, minimum, maximum)
        loads = effort if compute_efforts else None
        factors = {}
        for channel, key, scale in plan.scales:
            factor = -params._leaves[key] if key else jnp.asarray(scale, dtype=q.dtype)
            valid &= factor < 0
            factors[channel] = factor
            if loads is not None:
                loads = loads.at[:, channel].multiply(factor)
        if geared_channels.size:
            gear = _columns(params, plan.gear_keys)
            coordinates = coordinates.at[:, geared_channels].set(
                q[:, position_indices] * gear
            )
            if compute_efforts:
                matrix = matrix.at[:, velocity_indices, 0].add(
                    gear * effort[:, geared_channels]
                )
            else:
                matrix = matrix.at[:, velocity_indices, geared_channels].set(gear)
            valid &= jnp.all(gear != 0, axis=1)
        if plan.length_keys:
            coordinates, matrix, valid_tendons = _project_tendons(
                plan, params, q, coordinates, matrix, loads
            )
            valid &= valid_tendons

        for channel, position, velocity, ratio in plan.affine:
            coordinates = coordinates.at[:, channel].add(q[:, position] * ratio)
            if compute_efforts:
                matrix = matrix.at[:, velocity, 0].add(effort[:, channel] * ratio)
            else:
                matrix = matrix.at[:, velocity, channel].add(ratio)
        for channel, bias in plan.biases:
            coordinates = coordinates.at[:, channel].add(bias)
        for channel, start, end in plan.chords:
            first, last = (
                runtime.forward_kinematics(params, state, f, errors="return")[0]
                for f in (start, end)
            )
            left, right = (
                runtime.jacobian(params, state, f, errors="return")[0]
                for f in (start, end)
            )
            delta = last[:, :3, 3] - first[:, :3, 3]
            length = jnp.linalg.norm(delta, axis=1)
            coordinates = coordinates.at[:, channel].add(-length)
            gradient = jnp.einsum(
                "wi,wij->wj", delta / length[:, None], left[:, 3:] - right[:, 3:]
            )
            if compute_efforts:
                matrix = matrix.at[:, :, 0].add(gradient * loads[:, channel, None])
            else:
                matrix = matrix.at[:, :, channel].add(gradient)
        for channel, factor in factors.items():
            coordinates = coordinates.at[:, channel].multiply(factor)
            if not compute_efforts:
                matrix = matrix.at[:, :, channel].multiply(factor[..., None])
        transmission_rates = (
            jnp.zeros_like(coordinates)
            if compute_efforts
            else jnp.einsum("wve,wv->we", matrix, v)
        )
        generalized_force = matrix[:, :, 0] if compute_efforts else jnp.zeros_like(v)
        if external_force is not None:
            generalized_force = generalized_force + external_force
        terms = ActuationTerms(
            generalized_force,
            actuator_state_dot,
            matrix,
            coordinates,
            transmission_rates,
            effort,
        )
        for value in terms:
            valid &= jnp.all(jnp.isfinite(value), axis=tuple(range(1, value.ndim)))
        result = ActuationTerms(
            *(
                jnp.where(
                    valid.reshape((num_worlds,) + (1,) * (value.ndim - 1)),
                    value,
                    jnp.nan,
                )
                for value in terms
            )
        )
        return {model: result}, make_status(~valid, OPERATION_IDS["actuation"])

    return evaluate


def route_points(
    first: Array, second: Array, nodes: np.ndarray | None, samples: Array | None = None
) -> Array:
    """Map transmission samples to world points.

    Args:
        first: Material poses or first chord pose.
        second: Reference lengths or last chord pose.
        nodes: Prescribed samples, or None for a chord.
        samples: Optional custom offsets and slopes per world.

    Returns:
        Batched world positions.
    """
    if nodes is None:
        return jnp.stack((first[:, :3, 3], second[:, :3, 3]), axis=1)
    distance = second[:, None] * jnp.asarray(nodes[:, 1], dtype=first.dtype)
    y, z, dy, dz, _, kind = jnp.asarray(nodes[:, 2:], dtype=first.dtype).T
    if samples is not None:
        y, z = samples[:, -len(nodes) :, 0], samples[:, -len(nodes) :, 1]
    angle = z + distance * dy
    local_y = jnp.where(
        kind == 2, y * jnp.cos(angle), jnp.where(kind == 1, y, y + distance * dy)
    )
    local_z = jnp.where(
        kind == 2, y * jnp.sin(angle), jnp.where(kind == 1, z, z + distance * dz)
    )
    return (
        first[:, :, :3, 3]
        + local_y[..., None] * first[:, :, :3, 1]
        + local_z[..., None] * first[:, :, :3, 2]
    )
