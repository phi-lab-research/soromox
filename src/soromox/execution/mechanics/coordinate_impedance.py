"""Assemble passive loads and factor couplings between elimination blocks."""

from collections import defaultdict
from dataclasses import dataclass
from math import fsum

import numpy as np

from ...model import Model
from .blocks import BlockSchedule


@dataclass(frozen=True)
class CoordinateImpedanceTerms:
    """Store the combined impedance in generalized velocity order.

    Attributes:
        pairs: Row and column of each nonzero entry in row order.
        coefficients: Stiffness and damping for each pair.
        preload: Sum of stiffness times rest position per row.
        coupled_joint_blocks: Velocity spans to eliminate together for implicit steps.
    """

    pairs: np.ndarray
    coefficients: np.ndarray
    preload: np.ndarray
    coupled_joint_blocks: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class CoordinateImpedanceDecomposition:
    """Represent nonlocal impedance by independent effort directions.

    Attributes:
        impedance_factor: Rows U with U.T @ U = h D + h² K for nonlocal components.
        projected_spring_coefficients: Map from positions to projected spring loads.
        projected_preload: Projected spring load at zero position.
        local_coordinate_impedance: Terms included in the local elimination blocks.
    """

    impedance_factor: np.ndarray
    projected_spring_coefficients: np.ndarray
    projected_preload: np.ndarray
    local_coordinate_impedance: CoordinateImpedanceTerms


def assemble_coordinate_impedance(model: Model) -> CoordinateImpedanceTerms:
    """Combine overlapping springs and dampers before partitioning the solve.

    Args:
        model: Built mechanism with resolved velocity indices.

    Returns:
        Nonzero pairs in deterministic order and the full preload vector.
    """
    entries = defaultdict(list)
    loads = defaultdict(list)
    for element, rows in model._impedance_indices.items():
        stiffness = np.asarray(element.stiffness)
        damping = np.asarray(element.damping)
        for row, value in zip(rows, stiffness @ element.rest, strict=True):
            loads[row].append(value)
        for i, j in zip(*np.nonzero((stiffness != 0) | (damping != 0)), strict=True):
            entries[rows[i], rows[j]].append((stiffness[i, j], damping[i, j]))
    preload = np.zeros(model.num_generalized_velocities)
    for row, values in loads.items():
        preload[row] = fsum(values)
    pairs, coefficients = [], []
    for pair, values in sorted(entries.items()):
        stiffness_values, damping_values = zip(*values, strict=True)
        k, d = fsum(stiffness_values), fsum(damping_values)
        if k or d:
            pairs.append(pair)
            coefficients.append((k, d))
    indices = np.asarray(pairs, np.int32).reshape(-1, 2)
    return CoordinateImpedanceTerms(
        indices,
        np.asarray(coefficients, float).reshape(-1, 2),
        preload,
        _coupled_joint_blocks(model, indices),
    )


def _connected_components(pairs: np.ndarray) -> list[np.ndarray]:
    """Identify coupled velocity rows after summing overlapping elements.

    Args:
        pairs: Nonzero stiffness or damping entries.

    Returns:
        Sorted indices for each connected set of at least two coordinates.
    """
    neighbors = defaultdict(set)
    for row, column in pairs:
        if row != column:
            neighbors[row].add(column)
            neighbors[column].add(row)
    components = []
    while neighbors:
        seed = next(iter(neighbors))
        pending = [seed]
        connected = set()
        while pending:
            node = pending.pop()
            if node not in connected:
                connected.add(node)
                pending.extend(neighbors.pop(node))
        components.append(np.asarray(sorted(connected)))
    return components


def _coupled_joint_blocks(
    model: Model, pairs: np.ndarray
) -> tuple[tuple[int, int], ...]:
    """Group impedance components contained in a single compound joint.

    Args:
        model: Mechanism defining the ordered motions of each joint.
        pairs: Combined stiffness and damping sparsity pattern.

    Returns:
        Minimal contiguous spans in velocity order. Overlapping spans share
        a block because elimination must preserve the order of the pivots.
    """
    if not len(pairs):
        return ()
    owners = {
        index: layout.joint
        for layout in model.joint_layouts
        if layout.joint.motions
        for index in range(layout.v.start, layout.v.stop)
    }
    if not owners:
        return ()
    spans = sorted(
        (int(rows[0]), int(rows[-1]) + 1)
        for rows in _connected_components(pairs)
        if rows[0] in owners and owners[rows[0]] is owners.get(rows[-1])
    )
    blocks: list[tuple[int, int]] = []
    for start, stop in spans:
        if blocks and start < blocks[-1][1]:
            start, stop = blocks[-1][0], max(stop, blocks[-1][1])
            blocks.pop()
        blocks.append((start, stop))
    return tuple(blocks)


def _nonlocal_components(
    model: Model, pairs: np.ndarray, schedule: BlockSchedule | None
) -> list[np.ndarray]:
    """Find connected loads spanning multiple joint or strain blocks.

    Args:
        model: Resolved joint motions and strain cells.
        pairs: Nonzero stiffness or damping entries.
        schedule: Resolved elimination blocks when attachments can merge cells.

    Returns:
        Ordered velocity indices for each component requiring a correction.
    """
    if schedule is None:
        blocks: dict[int, object] = {
            index: (coordinate.owner, coordinate.cell)
            for element, indices in model._impedance_indices.items()
            for index, coordinate in zip(indices, element.coordinates, strict=True)
        }
    else:
        blocks = {
            index: first
            for first, stop in schedule.blocks[:, :2]
            for index in range(first, stop)
        }
    return [
        rows
        for rows in _connected_components(pairs)
        if any(blocks[i] != blocks[rows[0]] for i in rows[1:])
    ]


def _factor_component(
    stiffness: np.ndarray, damping: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    """Factor the effective impedance in dimensionless coordinates.

    Args:
        stiffness: Component stiffness in coordinate order.
        damping: Component damping in the same order.
        dt: Positive step duration in seconds.

    Returns:
        Factor U and projection P such that U.T @ P preserves loads in
        the range of the effective impedance.
    """
    effective = dt * (damping + dt * stiffness)
    # Equilibrate first so a change of units or a weak independent
    # coordinate cannot determine the rank of the other coordinates.
    scale = np.sqrt(np.maximum(np.diag(effective), 0.0))
    scale[scale == 0] = 1.0
    normalized = effective / scale[:, None] / scale[None, :]
    eigenvalues, eigenvectors = np.linalg.eigh(normalized)
    keep = eigenvalues > len(scale) * np.finfo(float).eps * eigenvalues[-1]
    roots = np.sqrt(eigenvalues[keep])[:, None]
    directions = eigenvectors[:, keep].T
    return roots * directions * scale, directions / roots / scale


def decompose_coordinate_impedance(
    model: Model, dt: float, *, schedule: BlockSchedule | None = None
) -> CoordinateImpedanceDecomposition | None:
    """Bind only nonlocal impedance directions for a recursive implicit step.

    Args:
        model: Discretized mechanism with resolved impedance targets.
        dt: Positive integration step in seconds.
        schedule: Actual block schedule for rods with clipped attachments.

    Returns:
        Projected coefficients and remaining local terms, or None when
        all loads fit in the local blocks. For a nonlocal component the
        load is U.T @ (projected_preload - projected_spring_coefficients
        @ q - U @ v / dt - U @ a).
    """
    if not model._impedance_indices:
        return None
    terms = assemble_coordinate_impedance(model)
    components = _nonlocal_components(model, terms.pairs, schedule)
    if not components:
        return None
    num_dofs = model.num_generalized_velocities
    local = np.ones(num_dofs, dtype=bool)
    offsets = np.empty(num_dofs, dtype=int)
    by_row = np.searchsorted(terms.pairs[:, 0], np.arange(num_dofs + 1))
    factors, springs, preloads = [], [], []
    for indices in components:
        local[indices] = False
        offsets[indices] = np.arange(len(indices))
        stiffness = np.zeros((len(indices), len(indices)))
        damping = np.zeros_like(stiffness)
        for i, row in enumerate(indices):
            entries = slice(by_row[row], by_row[row + 1])
            columns = offsets[terms.pairs[entries, 1]]
            stiffness[i, columns], damping[i, columns] = terms.coefficients[entries].T
        factor, projection = _factor_component(stiffness, damping, dt)
        response = np.zeros((len(factor), num_dofs))
        spring = np.zeros_like(response)
        response[:, indices] = factor
        spring[:, indices] = projection @ stiffness
        factors.append(response)
        springs.append(spring)
        preloads.append(projection @ terms.preload[indices])
    keep = local[terms.pairs[:, 0]]
    return CoordinateImpedanceDecomposition(
        np.vstack(factors),
        np.vstack(springs),
        np.concatenate(preloads),
        CoordinateImpedanceTerms(
            terms.pairs[keep],
            terms.coefficients[keep],
            terms.preload * local,
            terms.coupled_joint_blocks,
        ),
    )
