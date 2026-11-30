"""Compare standard and recursive JAX GVS dynamics on CPU in float64.

Run from the repository root with JAX_PLATFORMS=cpu and PYTHONPATH=src.
Both implementations receive the same changing inputs, compilation is measured
separately, and repeated execution is timed inside a compiled serial loop as
well as through the synchronous Python API. No rollout integrator is involved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from soromox.systems import GVS, GVSSegment, JointSpec, LinkSpec, StrainBasisSpec
from soromox.systems.components.inertia import spatial_inertia

CASES = {
    "constant": (1, 0, 5, False, False),
    "order3": (1, 3, 7, False, False),
    "quadrature20": (1, 2, 20, False, False),
    "three_links": (3, 2, 7, False, False),
    "eight_links": (8, 1, 5, False, False),
    "order6": (3, 6, 10, False, False),
    "mixed": (6, 2, 7, True, False),
    "floating_full": (3, 2, 7, True, True),
    "wide_full": (4, 7, 12, False, True),
}


def make_model(name: str) -> GVS:
    """Cover order, quadrature, heterogeneous bases/joints and full inertia."""
    count, order, gauss, mixed, floating = CASES[name]
    bases = ("monomial", "legendre", "chebyshev", "fourier", "gaussian", "imq")
    joints = ("revolute", "planar", "helical", "spherical", "cylindrical", "free")
    segments = tuple(
        GVSSegment(
            link=LinkSpec.circular(
                length=0.15 + 0.01 * i,
                radius=0.012,
                density=1000.0,
                young_modulus=1.0e6,
                shear_modulus=3.5e5,
                material_damping_coefficient=2.0,
                reference_strain=[0.02 * i, 0.01, 0.0, 1.0, 0.0, 0.0],
            ),
            joint=JointSpec(type=joints[i % 6] if mixed else "fixed", pitch=0.01),
            basis=StrainBasisSpec(
                type=bases[i % 6] if mixed else "legendre",
                strain_selector=[1] * 6,
                basis_order=order,
            ),
            num_gauss_points=gauss + (i % 3 if mixed else 0),
        )
        for i in range(count)
    )
    model = GVS.from_segments(
        segments,
        backend="jax",
        scale_rotational_basis_by_length=True,
        floating_base=floating,
    )
    if floating:
        tip = spatial_inertia(
            jnp.full(count, 0.02),
            jnp.tile(jnp.array([0.01, -0.004, 0.002]), (count, 1)),
            jnp.tile(jnp.eye(3) * 1.0e-5, (count, 1, 1)),
        )
        model = model.update_link_params(tip_inertia=tip)
    return model


def state(model):
    """Deterministic nonzero configurations with valid floating quaternions."""
    q = 0.03 * jnp.sin(jnp.arange(model.num_internal_dofs) + 0.3)
    if model.floating_base:
        q = model.normalize_configuration(
            jnp.concatenate((jnp.array([0.1, -0.15, 0.05, 1.0, 0.02, -0.03, 0.04]), q))
        )
    v = 0.1 * jnp.cos(jnp.arange(model.num_velocities) + 0.2)
    return q, v


def compile_loop(fn, q, v, iterations):
    """Prevent loop-invariant hoisting by changing both state arguments."""

    def run(q, v):
        initial = jax.tree.map(jnp.zeros_like, fn(q, v))

        def body(i, accum):
            values = fn(q + i * 1.0e-6, v - i * 2.0e-6)
            return jax.tree.map(jnp.add, accum, values)

        return jax.lax.fori_loop(0, iterations, body, initial)

    start = time.perf_counter()
    compiled = jax.jit(run).lower(q, v).compile()
    return compiled, time.perf_counter() - start


def measure_case(name, iterations, repeats, scan_unroll=1, operation="terms"):
    # Production benchmarks also import the model helpers with an origin/main
    # source tree, which need not contain this prototype module.
    from soromox.systems.gvs import recursive

    model = make_model(name)
    q, v = state(model)
    functions = {
        "current": lambda q, v: model.dynamics_terms(q, v, backend="jax"),
        "recursive": lambda q, v: recursive.dynamics_terms(
            model, q, v, scan_unroll=scan_unroll
        ),
    }
    if operation == "forward":
        functions = {
            "current": lambda q, v: model.forward_dynamics(
                0.0, model.pack_state(q, v), backend="jax"
            ),
            "recursive": lambda q, v: recursive.forward_dynamics(
                model, 0.0, model.pack_state(q, v), scan_unroll=scan_unroll
            ),
        }
    loops, calls, compile_seconds, loop_compile_seconds = {}, {}, {}, {}
    for label, fn in functions.items():
        start = time.perf_counter()
        calls[label] = jax.jit(fn).lower(q, v).compile()
        compile_seconds[label] = time.perf_counter() - start
    expected = calls["current"](q, v)
    actual = calls["recursive"](q, v)
    errors = []
    forward_validation = None
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        if operation == "terms":
            np.testing.assert_allclose(a, b, rtol=1.0e-8, atol=1.0e-10)
        else:
            # Coupled solves amplify entrywise roundoff for ill-conditioned M.
            # Check the complete state derivative and the dynamics residual;
            # record conditioning and absolute errors rather than hiding them.
            relative_error = float(
                jnp.linalg.norm(a - b) / jnp.maximum(jnp.linalg.norm(b), 1.0e-30)
            )
            if not np.isfinite(relative_error) or relative_error > 1.0e-8:
                raise AssertionError(
                    f"Forward dynamics relative error {relative_error}"
                )
            mass, bias, gravity = model.dynamics_terms(q, v, backend="jax")
            rhs = (
                model.actuation_force(
                    q, jnp.zeros(model.num_actuators), qd=v, backend="jax"
                )
                - bias
                - gravity
                - model.elastic_force(q)
                - model.damping_matrix(q) @ v
            )
            residuals = {}
            for label, derivative in (("current", b), ("recursive", a)):
                acceleration = derivative[
                    model.num_coordinates : model.num_coordinates + model.num_velocities
                ]
                residual = float(
                    jnp.linalg.norm(mass @ acceleration - rhs)
                    / (
                        jnp.linalg.norm(mass) * jnp.linalg.norm(acceleration)
                        + jnp.linalg.norm(rhs)
                    )
                )
                if not np.isfinite(residual) or residual > 1.0e-12:
                    raise AssertionError(f"{label} scaled dynamics residual {residual}")
                residuals[label] = residual
            forward_validation = {
                "relative_l2_error": relative_error,
                "relative_l2_tolerance": 1.0e-8,
                "mass_condition_number": float(jnp.linalg.cond(mass)),
                "scaled_residuals": residuals,
                "scaled_residual_tolerance": 1.0e-12,
            }
        errors.append(float(jnp.max(jnp.abs(a - b))))
    for label, fn in functions.items():
        loops[label], loop_compile_seconds[label] = compile_loop(fn, q, v, iterations)
        for _ in range(3):
            jax.block_until_ready(loops[label](q, v))
            jax.block_until_ready(calls[label](q, v))
    samples = {label: [] for label in functions}
    latency = {label: [] for label in functions}
    for rep in range(repeats):
        for label in list(functions) if rep % 2 == 0 else list(reversed(functions)):
            start = time.perf_counter_ns()
            jax.block_until_ready(loops[label](q, v))
            samples[label].append(
                (time.perf_counter_ns() - start) / iterations / 1000.0
            )
            start = time.perf_counter_ns()
            for _ in range(20):
                jax.block_until_ready(calls[label](q, v))
            latency[label].append((time.perf_counter_ns() - start) / 20 / 1000.0)
    medians = {k: statistics.median(x) for k, x in samples.items()}
    result = {
        "case": name,
        "operation": operation,
        "scan_unroll": scan_unroll,
        "dofs": model.num_velocities,
        "segments": model.num_segments,
        "quadrature": [s.num_gauss_points for s in model.structure.segments],
        "max_abs_errors": dict(
            zip(
                ("M", "Cv", "G") if operation == "terms" else ("state_derivative",),
                errors,
                strict=True,
            )
        ),
        "forward_validation": forward_validation,
        "compile_seconds": compile_seconds,
        "loop_compile_seconds": loop_compile_seconds,
        "loop_us": medians,
        "speedup": medians["current"] / medians["recursive"],
        "samples_us": samples,
        "call_us": {k: statistics.median(x) for k, x in latency.items()},
    }
    print(
        f"{name:18s} n={model.num_velocities:3d} current={medians['current']:9.2f} us recursive={medians['recursive']:9.2f} us speedup={result['speedup']:.2f}x",
        flush=True,
    )
    return result


def main():
    # Historical prototype comparisons require the original production path.
    from soromox.systems import GVS

    if not hasattr(GVS, "_assemble_dynamics_terms_impl"):
        raise RuntimeError(
            "This historical prototype harness would compare the recursive path "
            "to itself after migration. Use benchmark_gvs_production.py with "
            "--baseline-root pointing to an extracted previous revision."
        )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--scan-unroll", type=int, default=1)
    parser.add_argument("--operation", choices=("terms", "forward"), default="terms")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.iterations < 1 or args.repeats < 1 or args.scan_unroll < 1:
        parser.error("iterations, repeats and scan-unroll must be positive")
    jax.config.update("jax_enable_x64", True)
    if jax.default_backend() != "cpu":
        raise RuntimeError("Run with JAX_PLATFORMS=cpu")
    root = Path(__file__).resolve().parents[2]
    sources = (
        "src/soromox/systems/gvs/core.py",
        "src/soromox/systems/gvs/recursive.py",
        "tools/benchmarks/benchmark_gvs_recursive.py",
    )
    metadata = {
        "base_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "source_sha256": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in sources
        },
        "jax": jax.__version__,
        "python": platform.python_version(),
        "cpu": next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            platform.processor(),
        ),
        "affinity": sorted(os.sched_getaffinity(0)),
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "iterations": args.iterations,
        "repeats": args.repeats,
        "float64": True,
    }
    results = []
    for name in args.cases:
        results.append(
            measure_case(
                name, args.iterations, args.repeats, args.scan_unroll, args.operation
            )
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps({"environment": metadata, "results": results}, indent=2) + "\n"
        )
        jax.clear_caches()


if __name__ == "__main__":
    main()
