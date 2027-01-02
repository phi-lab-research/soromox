"""Device diagnostics and explicit host checks."""

from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import numpy as np

# Each family has its own block of 100 IDs. Assign new operations explicitly
# within their family so public query order and diagnostic IDs can evolve
# independently. Zero is reserved for an unspecified operation.
OPERATION_IDS = {
    # Kinematics
    "forward_kinematics": 101,
    "jacobian": 102,
    "strain": 103,
    # System matrices
    "inertia_matrix": 201,
    "stiffness_matrix": 202,
    "damping_matrix": 203,
    "coriolis_matrix": 204,
    # Generalized forces
    "coriolis_force": 301,
    "gravity_force": 302,
    "passive_force": 303,
    "elastic_force": 304,
    "damping_force": 305,
    # Energies
    "kinetic_energy": 401,
    "gravitational_energy": 402,
    "elastic_energy": 403,
    "potential_energy": 404,
    "total_energy": 405,
    # Dynamics
    "dynamics_terms": 501,
    "static_residual": 505,
    "inverse_dynamics": 502,
    "forward_dynamics": 503,
    "constraint_dynamics": 506,
    "inertia_product": 504,
    # Actuation
    "actuation": 601,
    "allocation": 602,
    # Integration
    "fixed_step": 701,
    "diffrax": 702,
}


class StatusCode(IntEnum):
    """First numerical failure of a world."""

    OK = 0
    INVALID_INPUT = 1
    SINGULAR = 2
    NO_CONVERGENCE = 3
    STEP_LIMIT = 4
    INVALID_DERIVATIVE = 5


class NumericalError(RuntimeError):
    """One or more worlds failed during evaluation."""


@dataclass(frozen=True)
class Status:
    """Store one diagnostic record per requested world.

    Args:
        world_id: Global row IDs.
        code: Integer StatusCode values, zero on success.
        operation: Operation IDs for failed worlds, zero if unspecified.
        field: Field IDs or -1 for an unspecified field.
        step: First failing step or -1 outside integration.
        time: First failing time or NaN outside integration.
    """

    world_id: Any
    code: Any
    operation: Any
    field: Any
    step: Any
    time: Any

    def raise_if_failed(self) -> None:
        """Synchronize the status at a host boundary.

        Raises:
            NumericalError: If any requested world failed.
            RuntimeError: If a transformation prevents a host read.
        """

        def host(value: Any) -> np.ndarray:
            return value.numpy() if hasattr(value, "numpy") else np.asarray(value)

        try:
            codes = host(self.code)
        except TypeError as error:
            raise RuntimeError(
                "Check status outside tracing with errors='return'"
            ) from error
        failed = np.flatnonzero(codes)
        if failed.size:
            ids, ops, fields, steps, times = map(
                host, (self.world_id, self.operation, self.field, self.step, self.time)
            )
            raise NumericalError(
                ", ".join(
                    f"world {ids[i]}: {StatusCode(codes[i]).name} (operation {ops[i]}, field {fields[i]}, step {steps[i]}, time {times[i]})"
                    for i in failed
                )
            )
