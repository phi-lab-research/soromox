"""Spatial block elimination for serial GVS inertia systems.

A segment's distributed inertia couples its parent spatial velocity and its
local generalized velocities. Eliminating local coordinates from tip to root
avoids the poorly conditioned dense mass matrix of a long strain chain.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_solve

from soromox.systems.components.inertia import has_custom_inertia, spatial_mass_action
from soromox.systems.gvs.primitives import Joint


def factor(model, nodes, base_j):
    """Prepare reusable spatial block factors for a serial GVS chain.

    Args:
        model: GVS model supplying segment DOF counts, node layout, and base type.
        nodes: Local body operators and weighted inertias in serial node order.
        base_j: Root body velocity map, shape (6, num_velocities).

    Returns:
        A callable solving inertia systems for vector or matrix right-hand sides.
        Padded coordinates use isolated unit blocks and do not alter physical DOFs.
    """
    structure = model.structure.segments
    widths = []
    counts = []
    previous = 0
    for i, segment in enumerate(structure):
        widths.append(model.active_dof_prefixes[i] - previous)
        previous = model.active_dof_prefixes[i]
        joint = min(Joint.DICT_JOINT_TYPE_DOF[segment.joint.type], model.max_dof)
        count = int(joint > 0) + segment.num_gauss_points + 1
        if i == model.num_segments - 1 and not has_custom_inertia(model.params.link):
            count -= 1
        counts.append(count)
    width, count = max(widths), max(counts)
    xs, ss, inertias, indices, masks = [], [], [], [], []
    node = 0
    offset = model.num_base_velocities if model.floating_base else 0
    for dofs, size in zip(widths, counts, strict=True):
        x = nodes.inverse_adjoints[node : node + size]
        s = nodes.subspaces[node : node + size]
        ids = nodes.indices[node : node + size] - offset
        ids = jnp.where((ids >= 0) & (ids < dofs), ids, width)

        def scatter(value, local_indices):
            """Map padded node columns into a segment-local motion subspace.

            Args:
                value: Node motion columns, shape (6, padded_node_dofs).
                local_indices: Segment-local column indices; out-of-range entries are
                    padding.

            Returns:
                Motion subspace of shape (6, padded_segment_dofs), with padding dropped.
            """
            return (
                jnp.zeros((6, width), dtype=value.dtype)
                .at[:, local_indices]
                .add(value, mode="drop")
            )

        local_s = jax.vmap(scatter)(s, ids)
        xs.append(
            jnp.concatenate(
                (x, jnp.broadcast_to(jnp.eye(6, dtype=x.dtype), (count - size, 6, 6)))
            )
        )
        ss.append(jnp.pad(local_s, ((0, count - size), (0, 0), (0, 0))))
        inertias.append(
            jnp.pad(nodes.inertias[node : node + size], ((0, count - size), (0, 0)))
        )
        active = jnp.arange(width) < dofs
        masks.append(active)
        indices.append(
            jnp.where(active, offset + jnp.arange(width), model.num_velocities)
        )
        node += size
        offset += dofs
    xs, ss, inertias, indices, masks = map(
        jnp.stack, (xs, ss, inertias, indices, masks)
    )

    def local_blocks(x, s, inertia):
        """Accumulate distributed inertia blocks within one segment.

        Args:
            x: Node-to-parent inverse adjoints, shape (nodes_per_segment, 6, 6).
            s: Local motion maps, shape (nodes_per_segment, 6, padded_segment_dofs).
            inertia: Weighted diagonal or packed full spatial inertias at each node.

        Returns:
            Terminal transport and motion map, followed by parent, coupling, and local
            inertia blocks.
        """
        identity = jnp.eye(6, dtype=x.dtype)
        zero = jnp.zeros((6, width), dtype=x.dtype)
        initial = (
            identity,
            zero,
            jnp.zeros((6, 6), dtype=x.dtype),
            zero,
            jnp.zeros((width, width), dtype=x.dtype),
        )

        def step(carry, inputs):
            """Transport motion maps and accumulate one node contribution.

            Args:
                carry: Current transport, local Jacobian, and parent/coupling/local
                    inertia blocks.
                inputs: Node inverse adjoint, local motion map, and weighted spatial
                    inertia.

            Returns:
                Updated block-assembly carry and None as the unused scan output.
            """
            transport, jacobian, parent, cross, local = carry
            xi, si, mass = inputs
            transport = xi @ transport
            jacobian = xi @ jacobian + si
            mass_transport = spatial_mass_action(mass, transport)
            mass_jacobian = spatial_mass_action(mass, jacobian)
            return (
                transport,
                jacobian,
                parent + transport.T @ mass_transport,
                cross + transport.T @ mass_jacobian,
                local + jacobian.T @ mass_jacobian,
            ), None

        return jax.lax.scan(step, initial, (x, s, inertia))[0]

    transport, subspace, parent, cross, local = jax.vmap(local_blocks)(xs, ss, inertias)
    local = local + jax.vmap(jnp.diag)((~masks).astype(local.dtype))

    def eliminate(child, inputs):
        """Eliminate local coordinates from a segment and its descendants.

        Args:
            child: Articulated spatial inertia of the downstream chain, shape (6, 6).
            inputs: Terminal transport, motion map, and parent/coupling/local inertia
                blocks.

        Returns:
            Parent articulated inertia and the segment Cholesky factor and recovery
            gain.
        """
        x, s, a, b, d = inputs
        coupling = b + x.T @ child @ s
        diagonal = d + s.T @ child @ s
        if width:
            cholesky = jnp.linalg.cholesky(0.5 * (diagonal + diagonal.T))
            gain = cho_solve((cholesky, True), coupling.T)
        else:
            cholesky = diagonal
            gain = coupling.T
        articulated = a + x.T @ child @ x - coupling @ gain
        return 0.5 * (articulated + articulated.T), (cholesky, gain)

    root_inertia, (cholesky, gain) = jax.lax.scan(
        eliminate,
        jnp.zeros((6, 6), dtype=local.dtype),
        (transport, subspace, parent, cross, local),
        reverse=True,
    )
    base_map = base_j[:, : model.num_base_velocities] if model.floating_base else None
    root_factor = None
    if base_map is not None:
        root_mass = base_map.T @ root_inertia @ base_map
        root_factor = jnp.linalg.cholesky(0.5 * (root_mass + root_mass.T))

    def solve(rhs):
        """Solve an inertia system using the prepared segment factors.

        Args:
            rhs: Generalized force vector (nv,) or force columns (nv, columns).

        Returns:
            Generalized accelerations with the same shape as rhs.
        """

        def backward(load, inputs):
            """Reduce a segment force and transport its effective load upstream.

            Args:
                load: Downstream effective spatial load, shape (6,) or (6, columns).
                inputs: Segment transport, motion map, factor, recovery gain, and local
                    force.

            Returns:
                Effective parent load and the unconstrained local acceleration.
            """
            x, s, chol, projection, force = inputs
            reduced = force + s.T @ load
            free = cho_solve((chol, True), reduced) if width else reduced
            return x.T @ load - projection.T @ reduced, free

        zero = jnp.zeros((6,) + rhs.shape[1:], dtype=rhs.dtype)
        root_load, free = jax.lax.scan(
            backward,
            zero,
            (
                transport,
                subspace,
                cholesky,
                gain,
                jnp.take(rhs, indices, axis=0, mode="fill", fill_value=0),
            ),
            reverse=True,
        )
        base_acceleration = None
        if base_map is not None:
            base_acceleration = cho_solve(
                (root_factor, True),
                rhs[: model.num_base_velocities] + base_map.T @ root_load,
            )
            zero = base_map @ base_acceleration

        def forward(parent_acceleration, inputs):
            """Recover segment acceleration from the parent acceleration.

            Args:
                parent_acceleration: Parent spatial acceleration, shape (6,) or (6,
                    columns).
                inputs: Segment transport, motion map, recovery gain, and unconstrained
                    acceleration.

            Returns:
                Terminal spatial acceleration and local generalized acceleration.
            """
            x, s, projection, unconstrained = inputs
            acceleration = unconstrained - projection @ parent_acceleration
            return x @ parent_acceleration + s @ acceleration, acceleration

        acceleration = jax.lax.scan(forward, zero, (transport, subspace, gain, free))[1]
        result = jnp.zeros_like(rhs).at[indices].add(acceleration, mode="drop")
        if base_acceleration is not None:
            result = result.at[: model.num_base_velocities].set(base_acceleration)
        return result

    return solve
