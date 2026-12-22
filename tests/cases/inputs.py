"""World order and reproducible inputs. Coordinates use SI units."""

from dataclasses import dataclass

import numpy as np

SEED = 325
MIXED_Q = (0.8, -0.4, 0.25, 1.2, 0.6)
FOREARM_MASSES = (0.7, 0.9)


def directions(worlds: int, width: int, seed: int = SEED) -> np.ndarray:
    """Draw the same perturbations for every backend before dtype conversion."""
    return np.random.default_rng(seed).standard_normal((worlds, width))


@dataclass(frozen=True)
class World:
    """Expanded reference rows for the heterogeneous Warp example."""

    length: tuple[float, ...]
    density: tuple[float, ...]
    q: tuple[float, ...]
    v: tuple[float, ...]
    tension: tuple[float, ...]


FIVE_WORLDS = (
    World((0.20,), (950,), (0.1,), (0,), (2,)),
    World((0.12, 0.08), (1000, 1100), (0.1, -0.1), (0, 0), (3, 1)),
    World((0.20,), (1000,), (0.1,), (0.2,), (2,)),
    World((0.14, 0.09), (1000, 1100), (0.3, -0.2), (0, 0), (4, 1)),
    World((0.20,), (1050,), (0.1,), (0.4,), (2,)),
)
