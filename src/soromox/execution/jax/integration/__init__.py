"""JAX integration operations and shared checkpoint registration."""

import jax

from ...integration import Continuation
from .fixed import commit, rollout
from .partitioned import drift, kick
from .runge_kutta import combine

jax.tree_util.register_dataclass(
    Continuation,
    data_fields=["state", "valid", "solver_state"],
    meta_fields=["signature"],
)

__all__ = ["combine", "commit", "drift", "kick", "rollout"]
