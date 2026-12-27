"""Native constant strain."""

import jax
import numpy as np

from soromox import model as sm
from tests.execution.constant_cases import check_constant, rod


def test_constant() -> None:
    """Exercise JAX constant strain."""
    with jax.enable_x64(True):
        check_constant("jax", "cpu", np.asarray)


def test_rigid_reduction_trace() -> None:
    """Check that welded rigid links share a batch of scatter operations."""
    counts = []
    for count in (1, 4):
        root = rod("root", 0.1)
        spec = sm.ModelSpec(root)
        parent = root
        for i in range(count):
            child = rod(f"rod_{i}", 0.1)
            spec = spec.attach(child, parent=parent.tip)
            parent = child
        flexible = sm.GVS.legendre(order=0, strain_components=("kappa_z",))
        model = spec.build(
            spatial_discretization={
                link: flexible if link is root else sm.GVS.rigid()
                for link in spec.links
            }
        )
        run = model.prepare(backend="jax", device="cpu", num_worlds=2)
        params = run.parameters()
        state = run.state(params)
        graph = jax.make_jaxpr(
            lambda p, x, run=run: run.inertia_matrix(p, x, errors="return")
        )(params, state)
        counts.append(
            sum(e.primitive.name.startswith("scatter") for e in graph.jaxpr.eqns)
        )
    assert counts[0] == counts[1]
