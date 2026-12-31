"""Runtime contracts independent of numerical extras."""

from inspect import Parameter, signature

import numpy as np
import pytest

from soromox.execution import (
    ModelRuntime,
    NumericalError,
    Parameters,
    State,
    Status,
    UnsupportedQueryError,
    backends,
    mechanics,
)
from soromox.execution.actuation import queries as actuation
from soromox.execution.integration.fixed import FixedStepIntegrator
from soromox.execution.mechanics.queries import (
    ENERGIES,
    FORCE_COMPONENTS,
    SYSTEM_MATRICES,
)
from soromox.execution.status import OPERATION_IDS
from tests.cases.mechanisms import compliant_arm


class Probe:
    """Record launches to distinguish binding from execution."""

    def __init__(self):
        self.calls = 0

    def create_derivative_cache(self) -> object:
        """Return a placeholder for the Warp instruction cache."""
        return object()

    def select_device(self, device, dtype):
        return device

    def configure_workers(
        self, device: object, num_worlds: int, num_threads: int | None
    ) -> tuple[None, None]:
        """Represent execution without native workers.

        Args:
            device: Requested device.
            num_worlds: Runtime size.
            num_threads: Optional CPU worker limit.

        Returns:
            Absent worker count and pool.
        """
        return None, None

    def unsupported(self, model, name):
        if name not in mechanics.OPERATIONS:
            return "unavailable"

    def resolve(self, runtime, name):
        def evaluate(
            params: Parameters,
            state: State,
            *,
            target: object,
            generalized_input: object,
            implicit_integrator: FixedStepIntegrator | None,
            workspace: object,
            out: object,
            status: Status | None,
        ) -> tuple[tuple[tuple[np.ndarray, np.ndarray], np.ndarray], Status]:
            """Record a query and return nested values with synthetic diagnostics.

            Args:
                params: Physical parameters.
                state: Mechanical state.
                target: Selected frame.
                generalized_input: Applied force or prescribed acceleration.
                implicit_integrator: Integrator bound to a dynamics query.
                workspace: Optional scratch storage.
                out: Optional output buffers.
                status: Optional diagnostics buffers.

            Returns:
                Nested arrays and one status per world.
            """
            if name == "forward_kinematics":
                assert implicit_integrator is None
            self.calls += 1
            x = np.arange(runtime.num_worlds)
            return ((x, x), x), Status(x, x, x, x, x, x)

        return mechanics.bind(runtime, name, evaluate)


def test_binding_and_numerical_errors(monkeypatch):
    """Reuse query bindings and preserve nested return values."""
    probe = Probe()
    monkeypatch.setattr(backends, "load_backend", lambda name: probe)
    model = compliant_arm().build()
    run = model.prepare(backend="warp", num_worlds=2)
    op = run.query("forward_kinematics")
    assert op is run.query("forward_kinematics")
    assert op.explain()["worlds"] == ((0, 1),)
    with pytest.raises(UnsupportedQueryError, match="integrator"):
        run.query("step")
    args = Parameters(run, {}), State(run, {}), model.spec.root.tip
    assert probe.calls == 0
    with pytest.raises(ValueError, match="errors"):
        op(*args, errors="ignore")
    (pair, values), status = op(*args, errors="return")
    assert pair[0] is values
    with pytest.raises(NumericalError, match="world 1: INVALID_INPUT"):
        status.raise_if_failed()
    with pytest.raises(NumericalError):
        op(*args)


def test_world_identity_and_structure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep repeated model identities separate from different builds.

    Args:
        monkeypatch: Supply a backend that records numerical calls.
    """
    spec = compliant_arm()
    a, b = spec.build(), spec.build()
    with pytest.raises(UnsupportedQueryError, match="homogeneous"):
        ModelRuntime.from_models([a, b], backend="jax")
    with pytest.raises(ValueError, match="num_worlds"):
        a.prepare(backend="jax", num_worlds=0)
    with pytest.raises(ValueError, match="backend"):
        a.prepare(backend="auto")
    monkeypatch.setattr(backends, "load_backend", lambda name: Probe())
    run = ModelRuntime.from_models([a, b, a], backend="warp")
    assert run.groups == {a: (0, 2), b: (1,)}


def test_tree_and_closure_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve trees with and without closures before any numerical launch.

    Args:
        monkeypatch: Supply a backend that records numerical calls.
    """
    probe = Probe()
    monkeypatch.setattr(backends, "load_backend", lambda name: probe)
    spec = compliant_arm()
    tree = spec.attach(compliant_arm().root, parent=spec.root.tip)
    model = tree.build()
    for backend in ("jax", "warp"):
        assert callable(model.prepare(backend=backend).query("forward_kinematics"))
    for kind in ("point", "weld"):
        loop = tree.constrain(
            "bridge", tree.links[1].tip, tree.links[2].tip, kind=kind
        ).build()
        mixed = ModelRuntime.from_models([model, loop, model], backend="warp")
        assert callable(mixed.query("forward_kinematics"))
        assert callable(loop.prepare(backend="jax").query("forward_dynamics"))
    assert probe.calls == 0


def test_mechanical_signatures(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check argument order, defaults and keyword rules before launching a backend.

    Args:
        monkeypatch: Substitute an evaluator that records every launch.

    Returns:
        None. Verify the direct methods and their cached callables.
    """
    probe = Probe()
    monkeypatch.setattr(backends, "load_backend", lambda name: probe)
    runtime = compliant_arm().build().prepare(backend="warp")
    families = {
        "forward_kinematics": ("target",),
        "jacobian": ("target",),
        "strain": ("target",),
        "inertia_matrix": (),
        "coriolis_force": (),
        "gravity_force": (),
        "passive_force": (),
        "stiffness_matrix": (),
        "damping_matrix": (),
        "coriolis_matrix": (),
        "elastic_force": (),
        "damping_force": (),
        "kinetic_energy": (),
        "gravitational_energy": (),
        "elastic_energy": (),
        "potential_energy": (),
        "total_energy": (),
        "dynamics_terms": (),
        "static_residual": (),
        "inverse_dynamics": ("acceleration",),
        "forward_dynamics": ("control",),
        "inertia_product": ("acceleration",),
    }
    assert tuple(families) == mechanics.OPERATIONS
    expected_order = list(families)
    expected_order.insert(
        expected_order.index("jacobian") + 1, "jacobian_time_derivative"
    )
    assert [
        name for name in vars(ModelRuntime) if name in expected_order
    ] == expected_order
    with pytest.raises(UnsupportedQueryError, match="unregistered"):
        mechanics.bind(runtime, "unregistered", probe.resolve)
    with pytest.raises(UnsupportedQueryError, match="unregistered"):
        mechanics.output_shape("unregistered", 1, 2)
    for name, operands in families.items():
        direct = getattr(runtime, name)
        cached = runtime.query(name)
        assert signature(direct) == signature(cached)
        options = {"external_force": None} if name == "forward_dynamics" else {}
        if name == "jacobian":
            options["expressed_in"] = "world"
        options.update(errors="raise", workspace=None, out=None, status=None)
        expected = [
            Parameter(
                key,
                Parameter.POSITIONAL_OR_KEYWORD,
                default=None if key == "control" else Parameter.empty,
            )
            for key in ("params", "state", *operands)
        ]
        expected.extend(
            Parameter(key, Parameter.KEYWORD_ONLY, default=value)
            for key, value in options.items()
        )
        assert [
            arg.replace(annotation=Parameter.empty)
            for arg in signature(direct).parameters.values()
        ] == expected
        for operation in (direct, cached):
            with pytest.raises(TypeError, match="argument"):
                operation(None, None, argument=None)
    for forward in (runtime.forward_dynamics, runtime.query("forward_dynamics")):
        with pytest.raises(TypeError, match="tau"):
            forward(None, None, tau=None)
    assert probe.calls == 0


def test_constraint_dynamics_signature() -> None:
    """Keep mechanical inputs in forward dynamics order before solver options."""
    forward = signature(ModelRuntime.forward_dynamics).parameters
    constrained = signature(ModelRuntime.constraint_dynamics).parameters
    assert tuple(constrained) == (*tuple(forward)[:5], "regularization", "errors")
    for name in ("params", "state", "control", "external_force"):
        assert constrained[name].kind == forward[name].kind
        assert constrained[name].default == forward[name].default
    assert constrained["regularization"].kind == Parameter.KEYWORD_ONLY


def test_operation_ids() -> None:
    """Keep operation IDs distinct and independent of method order."""
    assert set(mechanics.OPERATIONS) <= OPERATION_IDS.keys()
    assert len(set(OPERATION_IDS.values())) == len(OPERATION_IDS)
    assert 0 not in OPERATION_IDS.values()
    families = {
        1: mechanics.KINEMATICS,
        2: SYSTEM_MATRICES,
        3: ("coriolis_force", "gravity_force", "passive_force", *FORCE_COMPONENTS),
        4: ENERGIES,
        5: (
            "dynamics_terms",
            "static_residual",
            "inverse_dynamics",
            "forward_dynamics",
            "constraint_dynamics",
            "inertia_product",
        ),
        6: ("actuation",),
        7: ("fixed_step", "diffrax"),
    }
    for family, names in families.items():
        assert all(OPERATION_IDS[name] // 100 == family for name in names)
    assert OPERATION_IDS["dynamics_terms"] == 501
    assert OPERATION_IDS["static_residual"] == 505
    assert OPERATION_IDS["inverse_dynamics"] == 502
    assert OPERATION_IDS["forward_dynamics"] == 503
    assert OPERATION_IDS["constraint_dynamics"] == 506
    assert OPERATION_IDS["inertia_product"] == 504
    assert (
        tuple(name for name in OPERATION_IDS if OPERATION_IDS[name] // 100 == 5)
        == families[5]
    )


def test_actuation_signatures(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check direct and bound actuation signatures without evaluating a model.

    Args:
        monkeypatch: Substitute a backend that counts launches.

    Returns:
        None. Verify query order and rejection of unknown names.
    """
    probe = Probe()
    monkeypatch.setattr(backends, "load_backend", lambda name: probe)
    runtime = compliant_arm().build().prepare(backend="warp")
    assert (
        tuple(name for name in vars(ModelRuntime) if name in actuation.OPERATIONS)
        == actuation.OPERATIONS
    )
    for name in actuation.OPERATIONS:
        bound = actuation.bind(runtime, name, probe.resolve)
        assert signature(getattr(runtime, name)) == signature(bound)
    with pytest.raises(UnsupportedQueryError, match="unregistered"):
        actuation.bind(runtime, "unregistered", probe.resolve)
    assert probe.calls == 0
