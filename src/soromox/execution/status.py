"""Device diagnostics and explicit host checks."""

from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import numpy as np

# Device kernels and diagnostics use the same IDs. Keep these stable when
# changing the presentation order of queries or adding a new query family.
OPERATION_IDS = {
    "forward_kinematics": 1,
    "jacobian": 2,
    "inertia_matrix": 3,
    "coriolis_force": 4,
    "gravity_force": 5,
    "passive_force": 6,
    "dynamics_terms": 9,
    "inverse_dynamics": 8,
    "forward_dynamics": 7,
    "actuation": 10,
    "fixed_step": 11,
    "diffrax": 12,
    "stiffness_matrix": 13,
    "damping_matrix": 14,
    "coriolis_matrix": 15,
    "elastic_force": 16,
    "damping_force": 17,
    "kinetic_energy": 18,
    "gravitational_energy": 19,
    "elastic_energy": 20,
    "potential_energy": 21,
    "total_energy": 22,
    "strain": 23,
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
        operation: Operation IDs.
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
