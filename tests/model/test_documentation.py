"""Verify the physical model API contracts exposed in the reference manual."""

import inspect
import re
from collections.abc import Callable
from dataclasses import fields, is_dataclass
from pathlib import Path

import soromox.model as smx


def test_model_reference_covers_public_api() -> None:
    """Give every public modeling symbol a single reference page."""
    reference = Path(__file__).resolve().parents[2] / "docs" / "api" / "model"
    targets = [
        name
        for page in reference.glob("*.md")
        for name in re.findall(
            r"^::: soromox\.model\.(\w+)$",
            page.read_text(encoding="utf-8"),
            re.MULTILINE,
        )
    ]
    assert sorted(targets) == sorted(smx.__all__)


def _check_signature(function: Callable, doc: str) -> None:
    """Compare the Google argument list with the annotated Python signature.

    Args:
        function: Constructor, factory, method or property getter to check.
        doc: Dedented documentation for that callable.

    Raises:
        AssertionError: If annotations, argument order or result details are missing.
    """
    signature = inspect.signature(function)
    name = function.__qualname__
    parameters = [p for p in signature.parameters.values() if p.name != "self"]
    for parameter in parameters:
        assert parameter.annotation is not inspect.Parameter.empty, (
            name,
            parameter.name,
        )
    args = doc.partition("Args:\n")[2].split("\n\n", 1)[0]
    documented = re.findall(r"^    \**(\w+):", args, re.MULTILINE)
    assert documented == [p.name for p in parameters], name
    if not inspect.isclass(function):
        assert signature.return_annotation is not inspect.Signature.empty, name
        assert "Returns:\n" in doc, name


def test_model_api_docstrings() -> None:
    """Keep constructor, factory, method and property documentation in source order."""
    for name in smx.__all__:
        symbol = getattr(smx, name)
        if inspect.isfunction(symbol):
            _check_signature(symbol, inspect.getdoc(symbol) or "")
        elif inspect.isclass(symbol) and is_dataclass(symbol):
            # Generated constructors take their argument documentation from the class.
            doc = inspect.getdoc(symbol.__init__) or ""
            if "Args:" not in doc:
                doc = inspect.getdoc(symbol) or ""
            _check_signature(symbol, doc)
            for key, member in vars(symbol).items():
                if key.startswith("_") and key != "__matmul__":
                    continue
                if isinstance(member, property):
                    member = member.fget
                elif isinstance(member, classmethod):
                    member = getattr(symbol, key)
                if inspect.isroutine(member):
                    _check_signature(member, inspect.getdoc(member) or "")


def test_joint_factories_follow_field_order() -> None:
    """Keep shared options in the same relative order across joint families."""
    field_names = [field.name for field in fields(smx.JointSpec)]
    for name, member in vars(smx.JointSpec).items():
        if isinstance(member, classmethod) and not name.startswith("_"):
            parameters = inspect.signature(getattr(smx.JointSpec, name)).parameters
            assert list(parameters) == [
                key for key in field_names if key in parameters
            ], name
