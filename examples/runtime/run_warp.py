"""Run the rod and articulated examples with the Warp extra."""

import numpy as np
import warp as wp
from mechanisms import articulated, bending_rod, simulate


def array(values: np.ndarray | list[list[float]]) -> wp.array:
    """Create double precision device operands.

    Args:
        values: Numeric host data.

    Returns:
        Warp CPU array.
    """
    return wp.array(values, dtype=wp.float64, device="cpu")


if __name__ == "__main__":
    for build in (bending_rod, articulated):
        print(build.__name__, simulate(build(), "warp", array).state.q.numpy()[:, -1])
