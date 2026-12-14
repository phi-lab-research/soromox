"""Physical strain components shared by PCS and GVS models."""

SPATIAL = ("kappa_x", "kappa_y", "kappa_z", "sigma_x", "sigma_y", "sigma_z")
PLANAR = ("kappa_z", "sigma_x", "sigma_y")


def validate_strain_components(
    names: tuple[str, ...], allowed: tuple[str, ...] = SPATIAL
) -> tuple[str, ...]:
    """Validate a single ordered subset without changing the coordinate layout.

    Args:
        names: Active strain components for one link.
        allowed: Physical strain names in canonical order for the model.

    Returns:
        The validated tuple, possibly empty.

    Raises:
        TypeError: If the selection is not a tuple of names.
        ValueError: If names are unknown, repeated, or out of order.
    """
    if not isinstance(names, tuple) or not all(isinstance(name, str) for name in names):
        raise TypeError("strain_components must be a tuple of strain component names.")
    if names != tuple(name for name in allowed if name in names):
        raise ValueError(
            f"strain_components must be a unique subset in canonical order {allowed}, got {names}."
        )
    return names
