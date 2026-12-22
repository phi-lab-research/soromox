"""Resolve public exports without importing numerical libraries at startup."""

from collections.abc import Sequence
from importlib import import_module
from sys import modules


def lazy_exports(
    package: str,
    groups: dict[str, Sequence[str]],
    *,
    aliases: dict[str, str] | None = None,
):
    """Resolve exports by name and cache each value on its owning module.

    Static imports under TYPE_CHECKING also expose these names to IDEs and
    the API documentation builder without loading the implementation.
    """
    sources = {name: module for module, names in groups.items() for name in names}
    aliases = aliases or {}
    namespace = vars(modules[package])

    def resolve(name: str):
        if name not in sources:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        try:
            value = getattr(
                import_module(sources[name], package), aliases.get(name, name)
            )
        except ModuleNotFoundError as error:
            if error.name not in {
                "jax",
                "scipy",
                "equinox",
                "diffrax",
                "slsqp_jax",
                "optimistix",
            }:
                raise
            if package == "soromox":
                # The selected namespace already supplied the installation hint.
                raise
            raise ModuleNotFoundError(
                f"{package}.{name} requires {error.name}. "
                "Install the current numerical systems with 'pip install soromox[legacy]'.",
                name=error.name,
            ) from error
        namespace[name] = value
        return value

    def names():
        return sorted(namespace.keys() | sources.keys())

    return list(sources), resolve, names
