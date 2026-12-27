"""Differentiate restoring forces and evaluate energies on a homogeneous batch."""

from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from ...mechanics import layout, observables
from ...status import OPERATION_IDS, StatusCode
from ..operands import map_worlds
from ..status import make_status
from .assembly import assemble
from .configuration import configuration_rate_matrix


def evaluate(
    run: Any, name: str, params: Any, state: Any, target: Any
) -> tuple[Array, Any]:
    """Evaluate observables on device with explicit status.

    Args:
        run: Runtime with uniform topology.
        name: Requested quantity.
        params: Physical inputs.
        state: Mechanical state.
        target: Optional set of strain samples.

    Returns:
        Native values and diagnostics.
    """
    model = run.models[0]
    if name == "strain":
        link, basis = observables.strain_map(model, target, run.num_worlds)
        ref = params._leaves[model, link.spec, "reference_strain"]
        value = map_worlds(
            lambda b, q, r: b @ q + r,
            run.num_worlds,
            run._ops.array(run, basis),
            state.q[:, link.layout.q],
            ref,
        )
        valid = jnp.isfinite(value.reshape(run.num_worlds, -1)).all(1)
    else:
        plan = layout.dynamics(model, run.num_worlds)

        def one(q: Array, v: Array, grid: Array, *fields: Array) -> tuple[Array, Array]:
            """Compute the selected operator in a single world.

            Args:
                q: Stored coordinates.
                v: Generalized velocities.
                grid: Resolved material locations.
                *fields: Physical parameters in traversal order.

            Returns:
                Value and physical validity.
            """
            p = jnp.concatenate([x.ravel() for x in fields])
            if name.endswith("_energy"):
                return assemble(plan, name, p, q, v, grid)

            def effort(x: Array, speed: Array) -> tuple[Array, Array]:
                """Read a force with its physical checks.

                Args:
                    x: Stored configuration.
                    speed: Velocity coordinates.

                Returns:
                    Generalized force and validity.
                """
                key = "coriolis_force" if name == "coriolis_matrix" else "passive_force"
                terms, ok = assemble(plan, key, p, x, speed, grid)
                return getattr(terms, key), ok

            if name == "stiffness_matrix":
                k, ok = jax.jacfwd(effort, has_aux=True)(q, v)
                return (k @ configuration_rate_matrix(q) if q.size != v.size else k), ok
            if name.endswith("_matrix"):
                d, ok = jax.jacfwd(effort, argnums=1, has_aux=True)(q, v)
                return (0.5 * d if name == "coriolis_matrix" else d), ok
            elastic, ok = effort(q, jnp.zeros_like(v))
            return (
                elastic if name == "elastic_force" else effort(q, v)[0] - elastic
            ), ok

        value, valid = map_worlds(
            one,
            run.num_worlds,
            state.q,
            state.v,
            run._ops.array(run, plan.path.coordinates),
            *(params._leaves[k] for k in plan.path.fields),
        )
    valid &= jnp.all(jnp.isfinite(value), axis=tuple(range(1, value.ndim)))
    status_codes = jnp.where(valid, 0, int(StatusCode.INVALID_INPUT))
    return value, make_status(status_codes, OPERATION_IDS[name])
