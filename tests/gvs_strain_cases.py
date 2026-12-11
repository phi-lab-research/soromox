"""Shared difficult configurations for analytical and native strain checks."""

STRAIN_EDGE_CASES = (
    ("zero_amplitude", (0.0, 5.0, 0.4)),
    ("zero_shape", (0.8, 0.0, 0.4)),
    ("localized_left", (1.0, 35.0, 0.04)),
    ("localized_right", (-0.8, -35.0, 0.96)),
    ("extreme_positive", (0.8, 1000.0, 0.4)),
    ("extreme_negative", (0.8, -1000.0, 0.4)),
    ("overlapping", (0.8, 5.0, 0.4)),
)


def strain_sample_points(coordinates):
    """Include endpoints, the feature center, and its flanks inside the link."""
    center, width = coordinates[2], max(abs(coordinates[1]), 1.0)
    return (
        0.0,
        max(0.0, center - 1 / width),
        center,
        min(1.0, center + 1 / width),
        1.0,
    )
