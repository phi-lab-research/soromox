"""Measure Warp model replacements and numerical edits through the first accepted step.

Run from the checkout with the Warp extra, for example
`python -m tools.benchmarks.benchmark_world_updates --device cuda:0`.
"""

import argparse
import json
from dataclasses import asdict
from time import perf_counter

import numpy as np
import warp as wp

from soromox import ModelRuntime, SemiImplicitEuler
from soromox.model import GVS
from soromox.model.presets import pendulum
from tests.cases.mechanisms import filtered_flexor


def measure(device: str, case: str, repeats: int) -> dict:
    """Measure one edit type after compiling the relevant device kernels.

    Args:
        device: Warp device alias.
        case: Edit applied to global world three.
        repeats: Timed independent runs after warmup.

    Returns:
        Latency, throughput, persistent field bytes, staging and reuse counters.
    """
    a = pendulum(lengths=(0.4,), masses=(1.0,)).build()
    b = pendulum(lengths=(0.4,), masses=(2.0,)).build()
    c = pendulum(lengths=(0.4,), masses=(3.0,)).build()
    rod = filtered_flexor().build(
        spatial_discretization=GVS.legendre(order=1, strain_components=("kappa_z",))
    )
    compatible = pendulum(lengths=(0.4,), masses=(1.5,)).build()
    samples = []
    for iteration in range(repeats + 1):
        run = ModelRuntime.from_models(
            [a, b, a, c, a], backend="warp", device=device, dtype="float64"
        )
        p, x, u = run.parameters(), run.allocate_state(), run.control()
        solver = run.integrator(SemiImplicitEuler(), dt=1e-4)
        solver.step(p, x, u)
        wp.synchronize_device(device)
        start = perf_counter()
        result = None
        if case == "numeric":
            p[c][c.spec.root].assign(mass=run.import_arrays(np.array([2.0])))
        elif case == "reset":
            x.world(3).assign(v=run.import_arrays(np.array([[0.0]])))
        else:
            replacement = {
                "compatible": compatible,
                "new_layout": rod,
                "overflow": b,
            }[case]
            result = run.replace_world_models({3: replacement}, p, x, u)
            run, p, x, u = result.runtime, result.params, result.state, result.control
            solver = run.integrator(SemiImplicitEuler(), dt=1e-4)
        solver.step(p, x, u)
        wp.synchronize_device(device)
        if iteration:
            samples.append(perf_counter() - start)
    info = (
        asdict(result.stats)
        if result
        else {
            "storage_bytes": sum(
                a.capacity for data in (p, x, u) for a in data._leaves.values()
            ),
            "staging_bytes": 0,
        }
    )
    return dict(
        case=case,
        device=device,
        repeats=repeats,
        p50_ms=float(np.median(samples) * 1000),
        p95_ms=float(np.percentile(samples, 95) * 1000),
        worlds_per_second=5 * repeats / sum(samples),
        **info,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=25)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    for case in ("numeric", "reset", "compatible", "new_layout", "overflow"):
        print(json.dumps(measure(args.device, case, args.repeats)))
