"""Check shared declarations for custom model components."""

from dataclasses import replace

import numpy as np
import pytest

import soromox.model as smx


def test_component_fields() -> None:
    """Preserve field order, dimensions and defaults independently of the caller."""
    gains = [1.0, 2.0]
    gain = smx.FieldSpec("gain", "1", gains)
    delay = smx.FieldSpec("delay", "s", (0.02,))
    schema = smx.ComponentSchema(
        name="motor", version="1", backends=("jax", "warp"), parameters=(delay, gain)
    )
    gains.reverse()
    assert schema.parameters == (delay, gain)
    assert gain.values == (1.0, 2.0)
    with pytest.raises(ValueError, match="unique"):
        replace(schema, parameters=(gain, gain))
    with pytest.raises(ValueError, match="finite|Invalid"):
        replace(gain, values=(np.inf,))
    with pytest.raises(ValueError, match="unit"):
        replace(gain, unit="")


def test_component_capabilities() -> None:
    """Require a version and distinct, supported backend and derivative names."""
    schema = smx.ComponentSchema(name="channel", version="1", backends=("warp",))
    assert schema.derivatives == ()
    with pytest.raises(ValueError, match="version"):
        replace(schema, version="")
    with pytest.raises(ValueError, match="backends"):
        replace(schema, backends=("auto",))
    with pytest.raises(ValueError, match="backends"):
        replace(schema, backends=("warp", "warp"))
    with pytest.raises(ValueError, match="derivatives"):
        replace(schema, derivatives=("mixed",))
