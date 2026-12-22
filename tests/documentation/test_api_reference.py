"""Check public exports against the API reference pages."""

import re
from pathlib import Path
from types import ModuleType

import pytest

from soromox import model


@pytest.mark.parametrize(("module", "directory"), [(model, "model")])
def test_api_reference_covers_public_exports(
    module: ModuleType, directory: str
) -> None:
    """Require exactly one reference directive for each public export.

    Args:
        module: Public module defining the exports in __all__.
        directory: Reference directory relative to docs/api.
    """
    reference = Path(__file__).resolve().parents[2] / "docs" / "api" / directory
    directive = re.compile(rf"^::: {re.escape(module.__name__)}\.(\w+)$", re.MULTILINE)
    targets = [
        name
        for page in reference.rglob("*.md")
        for name in directive.findall(page.read_text(encoding="utf-8"))
    ]
    assert sorted(targets) == sorted(module.__all__)
