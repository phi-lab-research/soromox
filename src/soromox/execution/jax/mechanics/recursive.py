"""Project station forces by transposing the forward velocity recursion."""

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.sparse.linalg import cg

from ...mechanics import layout
from ...status import StatusCode
from .assembly import _mass_properties
from .configuration import configuration_rate_matrix
from .kinematics import eval_frame_motion


def apply(
    plan: layout.Dynamics,
    name: str,
    params: Array,
    q: Array,
    v: Array,
    operand: Array,
    grid: Array,
) -> tuple[Array, Array]:
    """Evaluate serial dynamics without materializing station Jacobians or M.

    Args:
        plan: Mass points and traversal.
        name: Product or dynamics operation.
        params: Packed physical fields.
        q: Configuration in storage coordinates.
        v: Generalized velocities.
        operand: Acceleration or applied effort.
        grid: Material positions.

    Returns:
        Generalized effort or acceleration and status code.
    """
    free = q.size != v.size
    reduced = q[1:] if free else q
    mass, com, inertia, passive, valid = _mass_properties(plan, params, reduced)
    indices, axes, fields = plan.joints.T
    valid &= jnp.all(
        jnp.abs(jnp.linalg.norm(params[axes[:, None] + jnp.arange(3)], axis=1) - 1)
        < 1.0e-5
    )
    armature = jnp.zeros_like(v).at[indices].set(params[fields + layout.ARMATURE])

    def rate(x: Array, u: Array) -> Array:
        """Convert generalized velocity to storage rate.

        Args:
            x: Configuration.
            u: Velocity.

        Returns:
            Configuration derivative.
        """
        return configuration_rate_matrix(x) @ u if free else u

    def centers(x: Array) -> tuple[Array, Array]:
        """Apply the center offsets to each material frame.

        Args:
            x: Stored configuration.

        Returns:
            Center poses and validity.
        """
        frames, ok = eval_frame_motion(plan.path, params, x, grid)
        return frames.at[:, :3, 3].add(
            jnp.einsum("sij,sj->si", frames[:, :3, :3], com)
        ), ok

    def velocity(x: Array, u: Array) -> tuple[Array, Array]:
        """Transport one direction over the parent ordered motion path.

        Args:
            x: Configuration.
            u: Velocity direction.

        Returns:
            Angular and linear rates at every center.
        """
        pose, dpose, _ = jax.jvp(centers, (x,), (rate(x, u),), has_aux=True)
        skew = dpose[:, :3, :3] @ pose[:, :3, :3].transpose(0, 2, 1)
        return skew[:, [2, 0, 1], [1, 2, 0]], dpose[:, :3, 3]

    pose, ok = centers(q)
    valid &= (
        ok
        & jnp.isfinite(params).all()
        & jnp.isfinite(q).all()
        & jnp.isfinite(v).all()
        & jnp.isfinite(operand).all()
    )
    rotation = pose[:, :3, :3]
    tensor = rotation @ inertia @ rotation.transpose(0, 2, 1)
    _, forward = jax.linearize(lambda u: velocity(q, u), v)
    backward = jax.linear_transpose(forward, v)

    def spin(omega: Array) -> Array:
        """Multiply angular velocities by world inertia.

        Args:
            omega: Angular rates.

        Returns:
            Angular momenta.
        """
        return jnp.einsum("sij,sj->si", tensor, omega)

    def product(u: Array) -> Array:
        """Project center momenta and add joint armature.

        Args:
            u: Velocity direction.

        Returns:
            Inertia action.
        """
        angular, linear = forward(u)
        return backward((spin(angular), mass[:, None] * linear))[0] + armature * u

    converged = jnp.array(True)
    if name == "inertia_product":
        value = product(operand)
    else:
        (omega, _), (alpha, acceleration) = jax.jvp(
            lambda x: velocity(x, v), (q,), (rate(q, v),)
        )
        moment = spin(alpha) + jnp.cross(omega, spin(omega))
        force = mass[:, None] * (acceleration - params[:3])
        loads = backward((moment, force))[0] + passive
        impedance = jnp.asarray(plan.impedance, dtype=q.dtype)
        loads += impedance[:, 1:] @ jnp.concatenate((reduced, v)) - impedance[:, 0]
        loads = loads.at[indices].add(
            params[fields + layout.STIFFNESS]
            * (reduced[indices] - params[fields + layout.REST])
            + params[fields + layout.DAMPING] * v[indices]
        )
        if name == "recursive_inverse_dynamics":
            value = loads + product(operand)
        else:
            rhs = operand - loads
            tol = 1.0e-10 if q.dtype == jnp.float64 else 2.0e-5
            value, _ = cg(product, rhs, tol=tol, maxiter=4 * v.size + 8)
            converged = jnp.linalg.norm(
                product(value) - rhs
            ) <= 10 * tol * jnp.linalg.norm(rhs)
    code = jnp.where(
        valid & jnp.isfinite(value).all(),
        jnp.where(converged, 0, int(StatusCode.NO_CONVERGENCE)),
        int(StatusCode.INVALID_INPUT),
    )
    return jnp.where(code == 0, value, jnp.nan), code
