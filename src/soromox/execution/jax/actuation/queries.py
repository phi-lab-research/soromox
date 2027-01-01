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


def _norm_bias(vector: Array, rate: Array) -> Array:
    """Evaluate the transverse contribution to a length acceleration.

    Args:
        vector: Tangent or chord vectors with Cartesian components last.
        rate: Corresponding time derivatives.

    Returns:
        Squared transverse speed divided by length.
    """
    length = jnp.linalg.norm(vector, axis=-1, keepdims=True)
    unit = vector / length
    transverse = rate - unit * jnp.sum(unit * rate, axis=-1, keepdims=True)
    return jnp.sum(transverse**2, axis=-1) / length[..., 0]


def _project_tendons(
    actuation_layout: layout.ActuationLayout,
    params: Parameters,
    q: Array,
    coordinates: Array,
    matrix: Array,
    loads: Array | None,
    velocity: Array | None,
) -> tuple[Array, Array, Array, Array]:
    """Accumulate signed shortening and its virtual work at all routed nodes.

    Args:
        actuation_layout: Static channel and quadrature indices.
        params: Editable material properties.
        q: Generalized coordinates.
        coordinates: Signed displacements including geared coordinates.
        matrix: Effort projection or one accumulated force column.
        velocity: Generalized velocity for constraint bias, or None.
        loads: Scaled efforts for direct force projection, otherwise None.

    Returns:
        Updated coordinates, projection, per-world validity and transmission bias.
    """
    channels, links, q_start, v_start, num_modes, normalized = (
        actuation_layout.node_indices.T
    )
    length = _columns(params, actuation_layout.length_keys)[:, links]
    strain = _columns(params, actuation_layout.reference_strain_keys)[:, links, :]
    basis = jnp.asarray(actuation_layout.basis, dtype=q.dtype)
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
        actuation_layout.nodes, dtype=q.dtype
    ).T
    if actuation_layout.custom_profiles:
        columns = jnp.broadcast_to(jnp.stack((y, z, dy, dz)), (q.shape[0], 4, len(y)))
        for indices, key in actuation_layout.custom_profiles:
            count = indices.stop - indices.start
            columns = columns.at[:, :, indices].set(
                params._leaves[key][:, :count].swapaxes(1, 2)
            )
        y, z, dy, dz = columns.swapaxes(0, 1)
    zero = jnp.zeros_like(y)
    slope = jnp.stack((zero, dy, dz), axis=-1)
    offset = jnp.stack((zero, y, z), axis=-1) + (length * distance)[..., None] * slope
    if np.any(actuation_layout.nodes[:, 7]):
        local = jnp.stack((zero, y, z), -1)
        offset = jnp.where((profile == 1)[:, None], local, offset)
        slope = jnp.where((profile == 1)[:, None], slope / length[..., None], slope)
        if np.any(actuation_layout.nodes[:, 7] == 2):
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
    bias = jnp.zeros_like(coordinates)
    if width:
        force = (weight * direction / size)[..., None] * tangent
        wrench = jnp.concatenate((jnp.cross(offset, force), force), axis=-1)
        if np.any(normalized):
            wrench = wrench.at[..., :3].multiply(scale)
        values = jnp.einsum("wnj,nkj->wnk", wrench, basis)
        v_indices = np.where(active, v_start[:, None] + modes, 0)
        if velocity is not None:
            rate = jnp.einsum("wnk,nkj->wnj", velocity[:, v_indices], basis)
            if np.any(normalized):
                rate = rate.at[..., :3].multiply(scale)
            tangent_rate = direction[:, None] * (
                rate[..., 3:] + jnp.cross(rate[..., :3], offset)
            )
            bias = bias.at[:, channels].add(weight * _norm_bias(tangent, tangent_rate))
        if loads is None:
            matrix = matrix.at[:, v_indices, channels[:, None]].add(values)
        else:
            # Collapse shared route loads before quadrature projection.
            if np.any(
                actuation_layout.projection_channels
                != np.arange(len(actuation_layout.channels))
            ):
                loads = (
                    jnp.zeros_like(loads)
                    .at[:, actuation_layout.projection_channels]
                    .add(loads)
                )
            matrix = matrix.at[:, v_indices, 0].add(values * loads[:, channels, None])
    if np.any(
        actuation_layout.projection_channels
        != np.arange(len(actuation_layout.channels))
    ):
        coordinates = coordinates[:, actuation_layout.projection_channels]
        bias = bias[:, actuation_layout.projection_channels]
        if loads is None:
            matrix = matrix[:, :, actuation_layout.projection_channels]
    return coordinates, matrix, jnp.all((length > 0) & (size > 0), axis=1), bias


def _span_outlet_matches(
    link_length: Array, reference_link_length: float, allowed_length_increment: float
) -> Array:
    """Check the length change modulo complete helix turns.

    Args:
        link_length: Current lengths in metres.
        reference_link_length: Length at declaration.
        allowed_length_increment: Length per turn or zero for a sloped line.

    Returns:
        Boolean compatibility flags in input order.
    """
    length_change = link_length - reference_link_length
    if allowed_length_increment:
        length_change -= (
            jnp.round(length_change / allowed_length_increment)
            * allowed_length_increment
        )
    relative_tolerance = max(1e-10, 8 * jnp.finfo(link_length.dtype).eps)
    return (link_length > 0) & (
        jnp.abs(length_change)
        <= relative_tolerance * jnp.maximum(link_length, reference_link_length)
    )


def span_outlet_status(
    runtime: ModelRuntime,
    link_length: Array,
    reference_link_length: float,
    allowed_length_increment: float,
) -> Status:
    """Report incompatible material outlets for geometry queries.

    Args:
        runtime: Query runtime.
        link_length: Shared or per-world link lengths.
        reference_link_length: Original length.
        allowed_length_increment: Allowed length increment, zero for a fixed length.

    Returns:
        Per-world actuation status.
    """
    invalid = jnp.broadcast_to(
        ~_span_outlet_matches(
            link_length, reference_link_length, allowed_length_increment
        ),
        (runtime.num_worlds,),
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
    actuation_layout = layout.actuation_layout(model)
    checks = layout.span_outlet_checks(model)
    geared_channels = np.flatnonzero(
        actuation_layout.channels[:, layout.GEAR_INDEX] >= 0
    )
    position_indices = actuation_layout.channels[geared_channels, layout.COORDINATE_Q]
    velocity_indices = actuation_layout.channels[geared_channels, layout.COORDINATE_V]
    filtered = np.flatnonzero(actuation_layout.channels[:, layout.FILTER_INDEX] >= 0)

    def evaluate(
        params: Parameters,
        state: State,
        control: Control | None,
        external_force: Array | None,
        *,
        compute_efforts: bool,
        include_bias: bool = False,
    ) -> tuple[
        dict[Model, ActuationTerms] | tuple[dict[Model, ActuationTerms], Array], Status
    ]:
        """Evaluate the instantaneous projection and optional command dynamics.

        Args:
            params: Physical fields.
            state: Configuration, velocity and actuator state.
            control: Optional command channels.
            external_force: Additional generalized force.
            include_bias: Return channel convective accelerations with the model results.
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
            valid &= _span_outlet_matches(
                params._leaves[model, link, "length"], link.length, period
            )
        actuator_state_dot = jnp.zeros_like(state.actuator_state)
        effort = jnp.zeros_like(coordinates)
        if compute_efforts and model.num_efforts:
            command = (
                jnp.zeros_like(coordinates)
                if control is None
                else jnp.broadcast_to(
                    _columns(control, actuation_layout.command_keys)[..., 0],
                    coordinates.shape,
                )
            )
            valid &= jnp.all(jnp.isfinite(command), axis=1)
            lower, upper, minimum, maximum = jnp.asarray(
                actuation_layout.limits, dtype=q.dtype
            ).T
            effort = jnp.clip(command, lower, upper)
            if filtered.size:
                time_constant = _columns(params, actuation_layout.time_constant_keys)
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
        for channel, key, scale in actuation_layout.scales:
            factor = -params._leaves[key] if key else jnp.asarray(scale, dtype=q.dtype)
            valid &= factor < 0
            factors[channel] = factor
            if loads is not None:
                loads = loads.at[:, channel].multiply(factor)
        if geared_channels.size:
            gear = _columns(params, actuation_layout.gear_keys)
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
        bias = jnp.zeros_like(coordinates)
        if actuation_layout.length_keys:
            coordinates, matrix, valid_tendons, bias = _project_tendons(
                actuation_layout,
                params,
                q,
                coordinates,
                matrix,
                loads,
                v if include_bias else None,
            )
            valid &= valid_tendons

        for channel, position, velocity, ratio in actuation_layout.fixed_ratios:
            coordinates = coordinates.at[:, channel].add(q[:, position] * ratio)
            if compute_efforts:
                matrix = matrix.at[:, velocity, 0].add(effort[:, channel] * ratio)
            else:
                matrix = matrix.at[:, velocity, channel].add(ratio)
        for channel, offset in actuation_layout.coordinate_offsets:
            coordinates = coordinates.at[:, channel].add(offset)
        for channel, start, end in actuation_layout.chords:
            first_response, last_response = (
                runtime.query("jacobian").evaluate(
                    params,
                    state,
                    target=f,
                    include_pose=True,
                    include_bias=include_bias,
                )[0]
                for f in (start, end)
            )
            first, left = first_response[:2]
            last, right = last_response[:2]
            delta = last[:, :3, 3] - first[:, :3, 3]
            length = jnp.linalg.norm(delta, axis=1)
            coordinates = coordinates.at[:, channel].add(-length)
            if include_bias:
                rate = jnp.einsum("wij,wj->wi", right[:, 3:] - left[:, 3:], v)
                acceleration = last_response[2][:, 3:] - first_response[2][:, 3:]
                bias = bias.at[:, channel].add(
                    -_norm_bias(delta, rate)
                    - jnp.sum(delta * acceleration, axis=1) / length
                )
            gradient = jnp.einsum(
                "wi,wij->wj", delta / length[:, None], left[:, 3:] - right[:, 3:]
            )
            if compute_efforts:
                matrix = matrix.at[:, :, 0].add(gradient * loads[:, channel, None])
            else:
                matrix = matrix.at[:, :, channel].add(gradient)
        for channel, factor in factors.items():
            coordinates = coordinates.at[:, channel].multiply(factor)
            if include_bias:
                bias = bias.at[:, channel].multiply(factor)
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
        if include_bias:
            return ({model: result}, bias), make_status(
                ~valid, OPERATION_IDS["actuation"]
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
