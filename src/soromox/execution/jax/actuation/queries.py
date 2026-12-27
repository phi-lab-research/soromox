"""Map prescribed material line tangents to signed tendon work."""

import jax
import jax.numpy as jnp

from .... import model as sm
from ...actuation.layout import span_layout
from ..status import make_status


def _span(plan, length, reference, q):
    """Integrate negative length in the material frame.

    Args:
        plan: Static quadrature and basis.
        length: Reference link length.
        reference: Intrinsic strain.
        q: Configuration of one world.

    Returns:
        Shortening coordinate in meters.
    """
    weight, distance, y, z, dy, dz, direction = jnp.asarray(plan.nodes, dtype=q.dtype).T
    strain = reference + jnp.einsum(
        "nci,c->ni", jnp.asarray(plan.basis, dtype=q.dtype), q[plan.q]
    )
    zero = jnp.zeros_like(y)
    offset = jnp.stack((zero, y, z), axis=1)
    slope = jnp.stack((zero, dy, dz), axis=1)
    offset = offset + slope * (length * distance[:, None])
    tangent = (
        direction[:, None] * (strain[:, 3:] + jnp.cross(strain[:, :3], offset)) + slope
    )
    return -length * jnp.dot(weight, jnp.linalg.norm(tangent, axis=1))


def resolve(runtime):
    """Prepare the static route grids.

    Args:
        runtime: Homogeneous JAX runtime.

    Returns:
        A pure evaluator over world rows.
    """
    model = runtime.models[0]
    drives = model.spec.actuators
    plans = {
        d: tuple(span_layout(model, s) for s in d.transmission.route.elements)
        for d in drives
        if isinstance(d.transmission, sm.Tendon)
    }

    def evaluate(params, state, control, external, geometry):
        q, v = state.q, state.v
        n = q.shape[0]
        coords = []
        columns = []
        efforts = []
        rates = []
        valid = jnp.ones(n, dtype=bool)
        for d in drives:
            target = d.transmission
            if isinstance(target, sm.JointEffort):
                joint = model[target.joint].layout
                gear = params[d].gear
                coords.append(q[:, joint.q.start] * gear)
                columns.append(jnp.zeros_like(v).at[:, joint.v.start].set(gear))
                valid &= gear != 0
            else:
                value = (
                    jnp.zeros_like(q[:, 0])
                    if q.shape[1]
                    else jnp.zeros(n, dtype=q.dtype)
                )
                column = jnp.zeros_like(v)
                for plan in plans[d]:
                    p = params[plan.link]
                    length = jnp.broadcast_to(p.length, (n,))
                    valid &= length > 0
                    coord, gradient = jax.vmap(
                        jax.value_and_grad(
                            lambda length, ref, q, plan=plan: _span(
                                plan, length, ref, q
                            ),
                            argnums=2,
                        )
                    )(length, jnp.broadcast_to(p.reference_strain, (n, 6)), q)
                    value += coord
                    column = column.at[:, plan.v].add(gradient[:, plan.q])
                coords.append(value)
                columns.append(column)
            u = (
                jnp.zeros(n, dtype=q.dtype)
                if control is None or geometry
                else jnp.broadcast_to(control[d].u[:, 0], (n,))
            )
            valid &= jnp.isfinite(u)
            if d.command_ranges:
                u = jnp.clip(u, *d.command_ranges[0])
            if isinstance(target, sm.Tendon):
                u = jnp.maximum(u, 0.0)
            if d.command_filter and not geometry:
                z = state.actuator_state[:, model[d].actuator_state.start]
                tau = params[d].time_constant
                valid &= (tau > 0) & jnp.isfinite(tau) & jnp.isfinite(z)
                rates.append((u - z) / tau)
                u = z
            if d.effort_ranges:
                u = jnp.clip(u, *d.effort_ranges[0])
            efforts.append(jnp.maximum(u, 0.0) if isinstance(target, sm.Tendon) else u)
        matrix = (
            jnp.stack(columns, axis=2)
            if columns
            else jnp.zeros((*v.shape, 0), dtype=q.dtype)
        )
        coordinate = jnp.stack(coords, axis=1) if coords else v[:, :0]
        speed = jnp.einsum("wve,wv->we", matrix, v)
        zdot = jnp.stack(rates, axis=1) if rates else state.actuator_state[:, :0]
        force = (
            jnp.einsum("wve,we->wv", matrix, jnp.stack(efforts, axis=1))
            if efforts
            else jnp.zeros_like(v)
        )
        if external is not None:
            force = force + external
        values = (force, zdot, matrix, coordinate, speed)
        for arr in values:
            valid &= jnp.all(jnp.isfinite(arr), axis=tuple(range(1, arr.ndim)))
        return {
            model: tuple(
                jnp.where(valid.reshape((n,) + (1,) * (x.ndim - 1)), x, jnp.nan)
                for x in values
            )
        }, make_status(~valid, 10)

    return evaluate
