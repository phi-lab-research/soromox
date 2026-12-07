# ruff: noqa: E402
"""Compare complete dynamics Jacobians with component versus AD force blocks.

Run with ``JAX_PLATFORMS=cpu python tests/systems/benchmark_force_jacobians.py
--output results/force-jacobians.json``.
Both methods retain identical analytical inertia assembly and solve reuse.
Only force differentiation changes. Compilation is excluded from execution
timings; synchronized method order alternates between measurement blocks.
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from statistics import median
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from force_derivative_cases import build_model, inputs

from soromox.autodiff import custom_jvp_mode
from soromox.systems import SoftRobot


def ad_force_jacobians(robot, q, v, u):
    """Provide the previous all-AD force strategy for an isolated comparison."""
    dq, dv = jax.jacfwd(
        lambda q, v: robot._actuation_force(q, u, v) - robot.passive_force(q, v),
        argnums=(0, 1),
    )(q, v)
    du = jax.jacfwd(lambda u: robot._actuation_force(q, u, v))(u)
    return dq, dv, du


def benchmark_case(family, kind, segments, blocks, calls):
    """Measure full state, input, and external-effort Jacobians together."""
    model = build_model(family, kind, segments=segments, full=True)
    q, v, u, external = inputs(model)
    args = model.pack_state(q, v), u, external

    def query(y, u, external):
        return model.forward_dynamics_jacobians(0.0, y, (u, external))

    def compile_query():
        jax.clear_caches()
        eqx.clear_caches()
        start = time.perf_counter()
        executable = jax.jit(query).lower(*args).compile()
        return executable, time.perf_counter() - start

    with custom_jvp_mode(False):
        with patch.object(SoftRobot, "_applied_force_jacobians", ad_force_jacobians):
            baseline, baseline_compile = compile_query()
        component, component_compile = compile_query()
        methods = (baseline, component)
        reference, actual = [jax.block_until_ready(fn(*args)) for fn in methods]
        max_error = 0.0
        for a, b in zip(actual, reference, strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-7, atol=2e-5)
            max_error = max(max_error, float(jnp.max(jnp.abs(a - b))))
        for fn in methods:
            for _ in range(5):
                jax.block_until_ready(fn(*args))
        samples = [[], []]
        for block in range(blocks):
            for index in (0, 1) if block % 2 == 0 else (1, 0):
                start = time.perf_counter()
                for _ in range(calls):
                    jax.block_until_ready(methods[index](*args))
                samples[index].append(1000 * (time.perf_counter() - start) / calls)
    medians = [median(values) for values in samples]
    return {
        "family": family,
        "kind": kind,
        "segments": segments,
        "velocities": v.size,
        "ad_forces_ms": medians[0],
        "component_forces_ms": medians[1],
        "speedup": medians[0] / medians[1],
        "max_abs_error": max_error,
        "compile_seconds": [baseline_compile, component_compile],
        "samples_ms": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--families", nargs="+", choices=["pcs", "gvs"], default=["pcs", "gvs"]
    )
    parser.add_argument(
        "--kinds",
        nargs="+",
        choices=["identity", "threadlike", "impedance", "mixed"],
        default=["identity", "threadlike", "impedance"],
    )
    parser.add_argument("--segments", nargs="+", type=int, default=[1, 8])
    parser.add_argument("--blocks", type=int, default=20)
    parser.add_argument("--calls", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.blocks < 1 or args.calls < 1 or min(args.segments) < 1:
        parser.error("blocks, calls, and segment counts must be positive")
    jax.config.update("jax_enable_x64", True)
    paths = [
        "src/soromox/actuation/core.py",
        "src/soromox/actuation/threadlike/_derivatives.py",
        "src/soromox/actuation/threadlike/components.py",
        "src/soromox/systems/soft_robot.py",
        "src/soromox/systems/pcs/pcs.py",
        "src/soromox/systems/gvs/core.py",
        "tests/force_derivative_cases.py",
        "tests/systems/benchmark_force_jacobians.py",
    ]

    def hashes():
        return {
            path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
            for path in paths
        }

    result = {
        "jax": jax.__version__,
        "python": platform.python_version(),
        "platform": jax.default_backend(),
        "machine": platform.machine(),
        "cpu": next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            None,
        )
        if Path("/proc/cpuinfo").exists()
        else platform.processor(),
        "precision": "float64",
        "devices": [str(device) for device in jax.devices()],
        "affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "blocks": args.blocks,
        "calls": args.calls,
        "source_hashes": hashes(),
        "rows": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for family in args.families:
        for segments in args.segments:
            for kind in args.kinds:
                row = benchmark_case(family, kind, segments, args.blocks, args.calls)
                result["rows"].append(row)
                print(
                    json.dumps({k: v for k, v in row.items() if k != "samples_ms"}),
                    flush=True,
                )
                assert hashes() == result["source_hashes"], (
                    "Sources changed during benchmark"
                )
                args.output.write_text(json.dumps(result, indent=2) + "\n")
                jax.clear_caches()
                eqx.clear_caches()


if __name__ == "__main__":
    main()
