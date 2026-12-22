"""Single lazy import boundary for optional Warp dynamics executors."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from importlib import import_module
from typing import Any, cast

from jax import Array

from soromox.execution.types import (
    ActuationOperation,
    DynamicsActuationTerms,
    DynamicsTerms,
    KinematicsOperation,
    KinematicsResult,
    WarpExecutorKey,
)

WarpExecutor = Callable[[Any, Array, Array], DynamicsTerms]
WarpDynamicsActuationExecutor = Callable[
    [Any, Any, Array, Array, Array], DynamicsActuationTerms
]
WarpKinematicsExecutor = Callable[
    [Any, Array, Array, KinematicsOperation], KinematicsResult
]
WarpActuationExecutor = Callable[..., Array]

_EXECUTOR_MODULES: dict[WarpExecutorKey, str] = {
    "gvs": "soromox.execution.warp.gvs.executor",
    "pcs": "soromox.execution.warp.pcs.executor",
}
_FUSED_EXECUTOR_MODULES: dict[WarpExecutorKey, str] = {
    "gvs": "soromox.execution.warp.gvs.fused_executor",
    "pcs": "soromox.execution.warp.pcs.fused_executor",
}
_KINEMATICS_EXECUTOR_MODULES: dict[WarpExecutorKey, str] = {
    "gvs": "soromox.execution.warp.gvs.kinematics_executor",
    "pcs": "soromox.execution.warp.pcs.kinematics_executor",
}
_ACTUATION_EXECUTOR_MODULES: dict[WarpExecutorKey, str] = {
    "gvs": "soromox.execution.warp.gvs.actuation.executor",
    "pcs": "soromox.execution.warp.pcs.actuation.executor",
}


@cache
def load_straight_span_evaluator() -> Callable:
    """Load the optional free-space routing evaluator.

    Returns:
        A callable accepting routing parameters, a robot, and a configuration.

    Raises:
        ImportError: If the optional ``warp-lang`` dependency is unavailable.
        ModuleNotFoundError: If an unrelated dependency is missing.
    """
    try:
        module = import_module(
            "soromox.execution.warp.actuation.threadlike.straight_span_executor"
        )
    except ModuleNotFoundError as error:
        if error.name == "warp":
            raise ImportError(
                "Warp straight routing requires the optional 'warp-lang' dependency. "
                "Install it with `pip install soromox[warp]`."
            ) from error
        raise
    return module.evaluate


@cache
def load_executor(key: WarpExecutorKey) -> WarpExecutor:
    """Load and cache one family executor behind the optional-dependency boundary.

    Args:
        key: Registered system-family executor key.

    Returns:
        The family's batch-shaped ``execute_dynamics_terms`` function.

    Raises:
        KeyError: If ``key`` is not registered.
        ImportError: If the executor needs ``warp-lang`` and it is not installed.
        ModuleNotFoundError: If loading fails because another module is missing;
            unrelated import failures are deliberately preserved.
    """

    module_name = _EXECUTOR_MODULES[key]
    try:
        module = import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name == "warp":
            raise ImportError(
                "The requested dynamics executor requires the optional "
                "'warp-lang' dependency. Install it with "
                "`pip install soromox[warp]`."
            ) from error
        raise
    return cast(WarpExecutor, module.execute_dynamics_terms)


@cache
def load_dynamics_actuation_executor(
    key: WarpExecutorKey,
) -> WarpDynamicsActuationExecutor:
    """Load one fused family executor behind the optional-Warp boundary."""

    module_name = _FUSED_EXECUTOR_MODULES[key]
    try:
        module = import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name == "warp":
            raise ImportError(
                "The requested fused dynamics executor requires the optional "
                "'warp-lang' dependency. Install it with "
                "`pip install soromox[warp]`."
            ) from error
        raise
    return cast(
        WarpDynamicsActuationExecutor,
        module.execute_dynamics_and_threadlike_actuation_force,
    )


@cache
def load_kinematics_executor(key: WarpExecutorKey) -> WarpKinematicsExecutor:
    """Load one family kinematics executor behind the optional-Warp boundary.

    Args:
        key: Registered GVS or PCS executor family.

    Returns:
        The family's canonical batch-shaped kinematics executor.

    Raises:
        ImportError: If the optional ``warp-lang`` dependency is unavailable.
        KeyError: If ``key`` is not a registered family.
    """

    module_name = _KINEMATICS_EXECUTOR_MODULES[key]
    try:
        module = import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name == "warp":
            raise ImportError(
                "The requested kinematics executor requires the optional "
                "'warp-lang' dependency. Install it with "
                "`pip install soromox[warp]`."
            ) from error
        raise
    return cast(WarpKinematicsExecutor, module.execute_kinematics)


@cache
def load_actuation_executor(
    key: WarpExecutorKey, operation: ActuationOperation
) -> WarpActuationExecutor:
    """Load one linear-threadlike Warp actuation executor lazily."""

    module_name = _ACTUATION_EXECUTOR_MODULES[key]
    try:
        module = import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name == "warp":
            raise ImportError(
                "The requested actuation executor requires the optional "
                "'warp-lang' dependency. Install it with "
                "`pip install soromox[warp]`."
            ) from error
        raise
    return cast(
        WarpActuationExecutor, getattr(module, f"execute_actuation_{operation}")
    )


@cache
def load_material_evaluator() -> Callable:
    """Load the native sectional-material evaluator at the optional Warp boundary.

    Returns:
        Callable accepting a GVS model and a batch of internal configurations.

    Raises:
        ImportError: If the optional Warp dependency is unavailable.
    """
    try:
        module = import_module("soromox.execution.warp.gvs.material")
    except ModuleNotFoundError as error:
        if error.name == "warp":
            raise ImportError(
                "Warp material evaluation requires 'warp-lang'; "
                "install it with `pip install soromox[warp]`."
            ) from error
        raise
    return module.evaluate
