"""Shared validation and replacement operations for JAX parameter trees."""

from dataclasses import fields
from typing import Any, final

import equinox as eqx
import numpy as np
from jax import Array, core, dtypes, ensure_compile_time_eval, tree_util
from jax import numpy as jnp


def _contains_tracer(tree: Any) -> bool:
    """Return whether a parameter PyTree is currently under a JAX transform."""
    return any(isinstance(leaf, core.Tracer) for leaf in tree_util.tree_leaves(tree))


def _as_eager_numpy(value: Any) -> np.ndarray:
    """Read concrete values using JAX's input dtype normalization.

    Args:
        value: Concrete array, scalar, or sequence accepted by ``jnp.asarray``.
            Callers must exclude tracers before entering eager value checks.

    Returns:
        NumPy array with the dtype selected by JAX, including its X64 policy.
        Device values are synchronized and transferred to the host as needed.
        The original parameter and its placement are not modified.
    """
    if isinstance(value, Array) and value.dtype == dtypes.canonicalize_dtype(
        value.dtype
    ):
        return np.asarray(value)
    if isinstance(value, (bool, int, float, complex, np.generic, np.ndarray)):
        array = np.asarray(value)
        if array.dtype.kind in "biufc":
            # Normalize host inputs without a round trip through the device.
            return np.asarray(value, dtype=dtypes.canonicalize_dtype(array.dtype))
    return np.asarray(jnp.asarray(value))


class BaseSystemParams(eqx.Module):
    """Base class for dynamic system parameters stored as JAX PyTrees."""

    def replace(self, **updates: Any) -> "BaseSystemParams":
        """Return an immutable copy with selected fields replaced.

        Args:
            **updates: Parameter field names and their replacement values.
                Nested parameter components should first be replaced with their
                own ``replace`` method, then supplied as a top-level field.

        Returns:
            A validated parameter PyTree of the same concrete class.

        Raises:
            KeyError: If any update names an unknown parameter field.
            TypeError: If a replacement cannot be inserted into the PyTree.
            ValueError: If validation of the resulting parameters fails.
        """
        valid_names = {field.name for field in fields(self)}
        unknown_names = set(updates) - valid_names
        if unknown_names:
            unknown = ", ".join(sorted(unknown_names))
            raise KeyError(f"Unknown parameter field(s): {unknown}")

        updated = self
        for name, value in updates.items():
            value = self._normalize_replacement(name, value)
            updated = eqx.tree_at(
                lambda params, field_name=name: getattr(params, field_name),
                updated,
                value,
                is_leaf=lambda leaf: leaf is None,
            )
        updated.validate_for_update()
        return updated

    def _normalize_replacement(self, name: str, value: Any) -> Any:
        """Normalize a field replacement before rebuilding the PyTree."""
        return value

    def validate_structure(self) -> None:
        """Validate statically observable parameter structure.

        Returns:
            ``None``. Subclasses override this hook to raise on invalid types,
            shapes, PyTree layout, or static topology. Implementations must be
            safe when array leaves are JAX tracers.
        """
        return None

    def validate_values(self) -> None:
        """Validate eager value-dependent parameter invariants.

        Returns:
            ``None``. Subclasses override this hook for finiteness, physical
            domains, symmetry, and other checks requiring concrete values.
        """
        return None

    @final
    def validate(self) -> None:
        """Validate both parameter structure and eager numeric values."""
        self.validate_structure()
        self.validate_values()

    @final
    def validate_for_update(self) -> None:
        """Validate values when concrete and structure when dynamically traced."""
        self.validate_structure()
        if _contains_tracer(self):
            return
        with ensure_compile_time_eval():
            self.validate_values()

    def validate_structure_compatibility(self, structure: Any) -> None:
        """Validate statically observable compatibility with a model structure."""
        del structure

    def validate_value_compatibility(self, structure: Any) -> None:
        """Validate eager value compatibility with a model structure."""
        del structure

    @final
    def validate_against_structure(self, structure: Any) -> None:
        """Validate parameters fully against static construction choices.

        Args:
            structure: System-specific static structure to validate against.

        Returns:
            ``None`` after successful validation.

        Raises:
            ValueError: If intrinsic or structure-dependent validation fails.
        """
        self.validate()
        self.validate_structure_compatibility(structure)
        self.validate_value_compatibility(structure)

    @final
    def validate_for_update_against_structure(self, structure: Any) -> None:
        """Validate concrete values and traced structure against a model."""
        self.validate_structure()
        if _contains_tracer(self):
            self.validate_structure_compatibility(structure)
            return
        with ensure_compile_time_eval():
            self.validate_values()
        self.validate_structure_compatibility(structure)
        with ensure_compile_time_eval():
            self.validate_value_compatibility(structure)
