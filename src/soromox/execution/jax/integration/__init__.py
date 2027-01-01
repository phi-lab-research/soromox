"""JAX integration operations and shared checkpoint registration."""

from functools import partial

import jax

from ...integration import Continuation
from ...integration.partitioned import compose_partitioned_step
from .fixed import commit, rollout
from .partitioned import drift, kick
from .runge_kutta import combine

partitioned_step = partial(compose_partitioned_step, kick, drift)

jax.tree_util.register_dataclass(
    Continuation,
    data_fields=["state", "valid", "solver_state"],
    meta_fields=["signature"],
)

__all__ = ["combine", "commit", "drift", "kick", "partitioned_step", "rollout"]
