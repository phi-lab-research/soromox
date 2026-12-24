"""Check public Python signatures against their docstrings."""

import inspect
import re
from collections.abc import Callable
from dataclasses import is_dataclass
from types import ModuleType

import pytest

from soromox import model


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


@pytest.mark.parametrize("module", [model, model.routing])
def test_public_docstrings(module: ModuleType) -> None:
    """Check argument order, annotations and returns for public callables.

    Args:
        module: Public module exporting functions and dataclasses to inspect.
    """
    for name in module.__all__:
        symbol = getattr(module, name)
        if inspect.isfunction(symbol):
            _check_signature(symbol, inspect.getdoc(symbol) or "")
        elif inspect.isclass(symbol) and is_dataclass(symbol):
            # Generated constructors take their argument documentation from the class.
            doc = inspect.getdoc(symbol.__init__) or ""
            if "Args:" not in doc:
                doc = inspect.getdoc(symbol) or ""
            _check_signature(symbol, doc)
            for key, member in vars(symbol).items():
                if key.startswith("_") and key not in ("__matmul__", "__getitem__"):
                    continue
                if isinstance(member, property):
                    member = member.fget
                elif isinstance(member, classmethod):
                    member = getattr(symbol, key)
                if inspect.isroutine(member):
                    _check_signature(member, inspect.getdoc(member) or "")
