"""Local strain actions, with explicit built-in rules and custom-field AD fallbacks.

Only coordinate Jacobians and contracted derivatives are formed. In particular,
the third derivative needed by a Jacobian-rate direction is never stored.
"""

import equinox as eqx
import jax
import jax.numpy as jnp

from soromox.systems._strain_components import SPATIAL

from .composition import SumStrainParameterization
from .configuration_dependent import (
    GaussianPulseStrainParameterization,
    SigmoidStrainParameterization,
)
from .fixed_basis import FixedBasisStrainParameterization


def increment_kinematics(field, s, q, v):
    """Increment, coordinate Jacobian, velocity and contracted acceleration bias.

    Built-in fields use explicit expressions; no Jacobian-rate matrix or Hessian
    is constructed. Custom fields retain the local AD fallback. All expressions
    remain differentiable with respect to coordinates and field parameters.

    Args:
        field: Strain parameterization with static coordinate layout and numeric leaves.
        s: Normalized reference-link abscissa in ``[0, 1]``.
        q: Active link coordinates, shape ``(num_coordinates,)``.
        v: Active link coordinate rates, shape ``(num_coordinates,)``.

    Returns:
        Increment ``(6,)``, coordinate Jacobian ``(6, n)``, velocity ``(6,)``, and
        contracted acceleration bias ``(6,)``.
    """
    if type(field) is FixedBasisStrainParameterization:
        basis = field.basis(s)
        return basis @ q, basis, basis @ v, jnp.zeros(6, dtype=q.dtype)
    if type(field) is SumStrainParameterization:
        parts, offset = [], 0
        for child in field.parameterizations:
            end = offset + child.num_coordinates
            parts.append(increment_kinematics(child, s, q[offset:end], v[offset:end]))
            offset = end
        return (
            sum(p[0] for p in parts),
            jnp.concatenate([p[1] for p in parts], axis=1),
            sum(p[2] for p in parts),
            sum(p[3] for p in parts),
        )
    if type(field) not in (
        SigmoidStrainParameterization,
        GaussianPulseStrainParameterization,
    ):
        gradient = jax.jacfwd(field.increment, argnums=1)
        g, gd = jax.jvp(lambda c: gradient(s, c), (q,), (v,))
        return field.increment(s, q), g, g @ v, gd @ v

    a, b, c = field._coordinates(q)
    av, bv, cv = field._coordinates(v)
    distance = s - c
    z = b * distance
    zv = bv * distance - b * cv
    za = -2 * bv * cv
    f, f1, f2, _ = _shape_profile(field, z)
    gradient = jnp.stack((f, a * f1 * distance, -a * f1 * b), axis=-1)
    rows = jnp.asarray(
        [SPATIAL.index(c) for c in field.strain_components], dtype=jnp.int32
    )
    columns = jnp.arange(q.size).reshape(-1, 3)
    jacobian = (
        jnp.zeros((6, q.size), dtype=q.dtype)
        .at[rows[:, None], columns]
        .set(gradient, unique_indices=True)
    )
    return (
        field._assemble(a * f),
        jacobian,
        field._assemble(av * f + a * f1 * zv),
        field._assemble(2 * av * f1 * zv + a * (f2 * zv**2 + f1 * za)),
    )


def _shape_profile(field, z):
    """Scalar profile and its first three derivatives for the built-in shapes.

    Args:
        field: Strain parameterization with static coordinate layout and numeric leaves.
        z: Dimensionless argument of the scalar shape profile.

    Returns:
        Scalar profile and its first three derivatives with respect to the dimensionless
        argument.
    """
    if type(field) is SigmoidStrainParameterization:
        f = jax.nn.sigmoid(-z)
        return (
            f,
            -f * (1 - f),
            f * (1 - f) * (1 - 2 * f),
            -f * (1 - f) * (1 - 6 * f + 6 * f**2),
        )
    f = jnp.exp(-(z**2))
    return f, -2 * z * f, (4 * z**2 - 2) * f, (12 * z - 8 * z**3) * f


def increment_jvp(field, s, q, ds, dq, dfield=None):
    """Value-only action; avoids preparing a strain Jacobian or motion result.

    Args:
        field: Strain parameterization with static coordinate layout and numeric leaves.
        s: Normalized reference-link abscissa in ``[0, 1]``.
        q: Active link coordinates, shape ``(num_coordinates,)``.
        ds: Direction in normalized link abscissa.
        dq: Configuration direction with the same shape as ``q``.
        dfield: Optional PyTree direction in the parameterization numeric leaves.

    Returns:
        Six-component strain increment and its directional derivative.
    """
    if type(field) is FixedBasisStrainParameterization:
        basis, direction = jax.jvp(field.basis, (s,), (ds,))
        return basis @ q, direction @ q + basis @ dq
    if type(field) is SumStrainParameterization:
        value, direction = jnp.zeros(6, dtype=q.dtype), jnp.zeros(6, dtype=q.dtype)
        offset = 0
        for i, child in enumerate(field.parameterizations):
            end = offset + child.num_coordinates
            v, d = increment_jvp(
                child,
                s,
                q[offset:end],
                ds,
                dq[offset:end],
                None if dfield is None else dfield.parameterizations[i],
            )
            value, direction = value + v, direction + d
            offset = end
        return value, direction
    if type(field) in (
        SigmoidStrainParameterization,
        GaussianPulseStrainParameterization,
    ):
        a, b, c = field._coordinates(q)
        da, db, dc = field._coordinates(dq)
        z = b * (s - c)
        dz = db * (s - c) + b * (ds - dc)
        if type(field) is SigmoidStrainParameterization:
            value = jax.nn.sigmoid(-z)
            derivative = -value * (1 - value)
        else:
            value = jnp.exp(-(z**2))
            derivative = -2 * z * value
        return field._assemble(a * value), field._assemble(
            da * value + a * derivative * dz
        )
    if dfield is None:
        dfield = jax.tree.map(lambda _: None, field)
    return eqx.filter_jvp(
        lambda p, x, c: p.increment(x, c), (field, s, q), (dfield, ds, dq)
    )


def increment_motion_jvp(field, s, q, v, ds, dq, dv, dfield=None):
    """Return ``(increment, G, DG[v])`` and their joint directional action.

    Coordinates and rates are active, unpadded local arrays. ``ds`` is a
    normalized abscissa direction; ``dfield`` is an optional numeric PyTree
    direction. Built-in fields have static metadata only. Custom fields use AD
    locally, including their numeric parameter leaves.

    Args:
        field: Strain parameterization with static coordinate layout and numeric leaves.
        s: Normalized reference-link abscissa in ``[0, 1]``.
        q: Active link coordinates, shape ``(num_coordinates,)``.
        v: Active link coordinate rates, shape ``(num_coordinates,)``.
        ds: Direction in normalized link abscissa.
        dq: Configuration direction with the same shape as ``q``.
        dv: Velocity direction with the same shape as ``v``.
        dfield: Optional PyTree direction in the parameterization numeric leaves.

    Returns:
        Tuple ``(increment, G, DG[v])`` and matching directional changes; matrix shapes
        are ``(6, n)``.
    """
    if type(field) is FixedBasisStrainParameterization:
        basis, dbasis = jax.jvp(field.basis, (s,), (ds,))
        zero = jnp.zeros_like(basis)
        return (basis @ q, basis, zero), (dbasis @ q + basis @ dq, dbasis, zero)
    if type(field) is SumStrainParameterization:
        values, directions = [], []
        offset = 0
        for i, child in enumerate(field.parameterizations):
            end = offset + child.num_coordinates
            value, direction = increment_motion_jvp(
                child,
                s,
                q[offset:end],
                v[offset:end],
                ds,
                dq[offset:end],
                dv[offset:end],
                None if dfield is None else dfield.parameterizations[i],
            )
            values.append(value)
            directions.append(direction)
            offset = end

        def combine(parts):
            """Summed strain increments and concatenated coordinate Jacobian/Jacobian-rate
            blocks.

            Args:
                parts: Per-point or per-component intermediate results to combine.

            Returns:
                Summed strain increments and concatenated coordinate
                Jacobian/Jacobian-rate blocks.
            """
            return (
                sum(p[0] for p in parts),
                jnp.concatenate([p[1] for p in parts], axis=1),
                jnp.concatenate([p[2] for p in parts], axis=1),
            )

        return combine(values), combine(directions)
    if type(field) not in (
        SigmoidStrainParameterization,
        GaussianPulseStrainParameterization,
    ):
        if dfield is None:
            dfield = jax.tree.map(lambda _: None, field)

        def motion(p, x, coordinates, rates):
            """Evaluate a custom field and its first two coordinate actions.

            Args:
                p: Strain parameterization whose numeric leaves may be differentiated.
                x: Normalized reference-link abscissa.
                coordinates: Active local coordinate vector.
                rates: Local coordinate rates for the custom-field fallback.

            Returns:
                Custom-field increment, coordinate Jacobian, and Jacobian rate.
            """
            gradient = jax.jacfwd(p.increment, argnums=1)
            g, gd = jax.jvp(lambda c: gradient(x, c), (coordinates,), (rates,))
            return p.increment(x, coordinates), g, gd

        return eqx.filter_jvp(motion, (field, s, q, v), (dfield, ds, dq, dv))

    a, b, c = field._coordinates(q)
    av, bv, cv = field._coordinates(v)
    da, db, dc = field._coordinates(dq)
    dav, dbv, dcv = field._coordinates(dv)
    distance = s - c
    z = b * distance
    dz = db * distance + b * (ds - dc)
    zv = bv * distance - b * cv
    dzv = dbv * distance + bv * (ds - dc) - db * cv - b * dcv
    zero = jnp.zeros_like(a)
    zg = jnp.stack((zero, distance, -b), axis=-1)
    dzg = jnp.stack((zero, ds - dc, -db), axis=-1)
    zgv = jnp.stack((zero, -cv, -bv), axis=-1)
    dzgv = jnp.stack((zero, -dcv, -dbv), axis=-1)
    f, f1, f2, f3 = _shape_profile(field, z)
    e = jnp.array([1.0, 0.0, 0.0], dtype=q.dtype)

    def col(x):
        """Input array with a trailing singleton dimension for column broadcasting.

        Args:
            x: Scalar-profile array to broadcast across coordinate columns.

        Returns:
            Input array with a trailing singleton dimension for column broadcasting.
        """
        return x[..., None]

    g = col(f) * e + col(a * f1) * zg
    dg = col(f1 * dz) * e + col(da * f1 + a * f2 * dz) * zg + col(a * f1) * dzg
    gv = col(f1 * zv) * e + col(av * f1 + a * f2 * zv) * zg + col(a * f1) * zgv
    dgv = (
        col(f2 * dz * zv + f1 * dzv) * e
        + col(dav * f1 + av * f2 * dz + da * f2 * zv + a * f3 * dz * zv + a * f2 * dzv)
        * zg
        + col(av * f1 + a * f2 * zv) * dzg
        + col(da * f1 + a * f2 * dz) * zgv
        + col(a * f1) * dzgv
    )
    rows = jnp.asarray(
        [SPATIAL.index(c) for c in field.strain_components], dtype=jnp.int32
    )
    columns = jnp.arange(q.size).reshape(-1, 3)

    def assemble(matrix):
        """Six-row derivative matrix with active component blocks scattered into public
        coordinate order.

        Args:
            matrix: Local derivative matrix before scattering or padding.

        Returns:
            Six-row derivative matrix with active component blocks scattered into public
            coordinate order.
        """
        return (
            jnp.zeros((6, q.size), dtype=matrix.dtype)
            .at[rows[:, None], columns]
            .set(matrix, unique_indices=True)
        )

    return (field._assemble(a * f), assemble(g), assemble(gv)), (
        field._assemble(da * f + a * f1 * dz),
        assemble(dg),
        assemble(dgv),
    )
