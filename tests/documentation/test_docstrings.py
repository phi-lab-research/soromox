"""Check Python signatures against their docstrings."""

import ast
import inspect
import re
from collections.abc import Callable
from dataclasses import is_dataclass
from pathlib import Path
from types import ModuleType

import pytest

from soromox import model
from soromox.execution.arrays import Data, field_key
from soromox.execution.derivatives import DifferentiableQuery, InputCotangents
from soromox.execution.integration.fixed import FixedStepIntegrator
from soromox.execution.runtime import ModelRuntime


def _check_signature(function: Callable, doc: str) -> None:
    """Compare the Google argument list with the annotated Python signature.

    Args:
        function: Constructor, factory, method or property getter to check.
        doc: Dedented documentation for that callable.

    Returns:
        None. Assert that the signature agrees with its documentation.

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
    _check_arguments(name, [p.name for p in parameters], doc)
    if not inspect.isclass(function):
        assert signature.return_annotation is not inspect.Signature.empty, name
        assert "Returns:\n" in doc, name


def _check_arguments(name: str, parameters: list[str], doc: str) -> None:
    """Compare the documented argument names against the declaration.

    Args:
        name: Callable name for a failed assertion.
        parameters: Parameter names in signature order.
        doc: Dedented Google style docstring.

    Returns:
        None. Assert that all arguments appear in order.
    """
    args = doc.partition("Args:\n")[2].split("\n\n", 1)[0]
    documented = re.findall(r"^    \**(\w+):", args, re.MULTILINE)
    assert documented == parameters, name


def test_execution_docstrings() -> None:
    """Check private and nested functions without importing a numerical backend."""
    execution = Path(__file__).parents[2] / "src" / "soromox" / "execution"
    files = [
        path
        for package in (execution, execution / "jax", execution / "warp")
        for area in ("math", "mechanics", "derivatives", "constraints")
        for path in (package / area).rglob("*.py")
    ]
    files.extend([execution / "derivatives.py", execution / "warp" / "fields.py"])
    files.append(execution / "integration/diffrax.py")
    files.append(execution / "jax/integration/diffrax.py")
    files.append(execution / "jax/backend.py")
    files.append(execution / "warp/backend.py")
    files.extend((execution / "warp/scheduling").rglob("*.py"))
    files.extend(execution.glob("**/devices.py"))
    files.append(execution / "model_replacement.py")
    files.append(execution / "warp/model_replacement.py")
    files.append(execution / "warp/layouts.py")
    files.append(execution / "warp/actuation/expressions.py")
    files.append(execution / "warp/integration/expressions.py")
    files.append(execution / "jax/integration/partitioned.py")
    files.append(execution / "warp/integration/partitioned.py")
    files.append(execution / "jax/integration/runge_kutta.py")
    files.append(execution / "warp/integration/runge_kutta.py")
    for path in files:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.FunctionDef):
                continue
            name = f"{path.relative_to(execution)}:{node.lineno} {node.name}"
            doc = ast.get_docstring(node) or ""
            args = node.args
            fields = [
                *args.posonlyargs,
                *args.args,
                args.vararg,
                *args.kwonlyargs,
                args.kwarg,
            ]
            params = [arg for arg in fields if arg and arg.arg not in ("self", "cls")]
            assert all(arg.annotation for arg in params), name
            _check_arguments(name, [arg.arg for arg in params], doc)
            assert node.returns and "Returns:\n" in doc, name


@pytest.mark.parametrize(
    "operation",
    [
        ModelRuntime.query,
        ModelRuntime.replace_models,
        ModelRuntime.cross_section_contours,
        ModelRuntime.configuration_derivative,
        ModelRuntime.retract_configuration,
        ModelRuntime.configuration_difference,
        ModelRuntime.stiffness_matrix,
        ModelRuntime.damping_matrix,
        ModelRuntime.coriolis_matrix,
        ModelRuntime.elastic_force,
        ModelRuntime.damping_force,
        ModelRuntime.static_residual,
        ModelRuntime.kinetic_energy,
        ModelRuntime.gravitational_energy,
        ModelRuntime.elastic_energy,
        ModelRuntime.potential_energy,
        ModelRuntime.total_energy,
        ModelRuntime.strain,
        ModelRuntime.inertia_product,
        FixedStepIntegrator.query,
        Data.tangent,
        field_key,
        DifferentiableQuery,
        InputCotangents,
    ],
)
def test_execution_signatures(operation: Callable) -> None:
    """Check query options, directions and generated derivative constructors.

    Args:
        operation: Public execution method, field selector or dataclass.
    """
    _check_signature(operation, inspect.getdoc(operation) or "")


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
