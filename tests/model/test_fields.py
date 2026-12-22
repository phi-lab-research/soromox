"""Check parameter and state fields."""

from dataclasses import replace

import numpy as np
import pytest

import soromox.model as smx


def test_field_defaults() -> None:
    """Copy ordered vector defaults and reject invalid field declarations."""
    values = [1.0, 2.0]
    gain = smx.FieldSpec("gain", "1", values)
    values.reverse()
    assert gain.values == (1.0, 2.0)
    with pytest.raises(ValueError, match="finite|Invalid"):
        replace(gain, values=(np.inf,))
    with pytest.raises(ValueError, match="unit"):
        replace(gain, unit="")
    with pytest.raises(ValueError, match="values"):
        replace(gain, values=())
