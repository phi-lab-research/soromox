"""Compare batched JAX forward dynamics on GPU, without differentiation.

Run with JAX_PLATFORMS=cuda, PYTHONPATH=src, GPU preallocation disabled, and
an appropriate XLA_PYTHON_CLIENT_MEM_FRACTION. Each model/batch pair runs in
a fresh process; both implementations are timed in alternating order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CASES = ("three_links", "eight_links", "mixed", "long16")


def gpu_state():
    fields = (
        "name,memory.total,memory.used,memory.free,utilization.gpu,"
        "utilization.memory,temperature.gpu,driver_version"
    )
    values = (
        subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            text=True,
        )
        .splitlines()[0]
        .split(", ")
    )
    return dict(zip(fields.split(","), values, strict=True))


def worker(args):
    import jax
    import jax.numpy as jnp
    import jaxlib
    import numpy as np
    from benchmark_gvs_recursive import CASES as MODEL_CASES
    from benchmark_gvs_recursive import make_model, state

    from soromox.systems.gvs import recursive

    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)
    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU required: CPU fallback is not a benchmark result")
    MODEL_CASES["long16"] = (16, 2, 7, False, False)
    model = make_model(args.case)
    q0, v0 = state(model)
    row = jnp.arange(args.batch, dtype=jnp.float64)[:, None]
    qc = jnp.arange(q0.size, dtype=jnp.float64)[None, :] * 0.17
    vc = jnp.arange(v0.size, dtype=jnp.float64)[None, :] * 0.11
    # Distinct states prevent the batch from degenerating to broadcast work.
    q = q0[None] + 0.003 * (jnp.sin(row * 0.013 + qc) - jnp.sin(qc))
    v = v0[None] + 0.006 * (jnp.cos(row * 0.019 + vc) - jnp.cos(vc))
    jax.block_until_ready((q, v))

    def current(q, v):
        return model.forward_dynamics(0.0, model.pack_state(q, v), backend="jax")

    def proposed(q, v):
        return recursive.forward_dynamics(model, 0.0, model.pack_state(q, v))

    functions = {"current": jax.vmap(current), "recursive": jax.vmap(proposed)}
    order = ["current", "recursive"]
    if args.reverse_order:
        order.reverse()
    calls, loops, records = {}, {}, {}

    def memory(executable):
        m = executable.memory_analysis()
        result = {
            name: int(getattr(m, name))
            for name in (
                "argument_size_in_bytes",
                "output_size_in_bytes",
                "temp_size_in_bytes",
                "alias_size_in_bytes",
            )
        }
        result["buffer_total_bytes"] = (
            result["argument_size_in_bytes"]
            + result["output_size_in_bytes"]
            + result["temp_size_in_bytes"]
            - result["alias_size_in_bytes"]
        )
        return result

    for label in order:
        fn = functions[label]
        start = time.perf_counter()
        call = jax.jit(fn).lower(q, v).compile()
        compile_seconds = time.perf_counter() - start

        def loop(q, v, fn=fn):
            initial = jnp.zeros((args.batch, model.state_size), dtype=q.dtype)

            def body(i, accumulated):
                return accumulated + fn(q + i * 1e-6, v - i * 2e-6)

            return jax.lax.fori_loop(0, args.iterations, body, initial)

        start = time.perf_counter()
        compiled_loop = jax.jit(loop).lower(q, v).compile()
        loop_compile_seconds = time.perf_counter() - start
        scalar_memory, loop_memory = memory(call), memory(compiled_loop)
        records[label] = {
            "compile_seconds": compile_seconds,
            "loop_compile_seconds": loop_compile_seconds,
            "batch_memory": scalar_memory,
            "loop_memory": loop_memory,
        }
        required = max(
            scalar_memory["buffer_total_bytes"], loop_memory["buffer_total_bytes"]
        )
        if required > args.buffer_limit_gib * 2**30:
            records[label]["status"] = "exceeds_compiled_buffer_budget"
            continue
        calls[label], loops[label] = call, compiled_loop
        records[label]["status"] = "ready"

    snapshots = {label: [] for label in calls}
    for label, call in calls.items():
        for offset in (0, args.iterations - 1):
            snapshots[label].append(
                np.asarray(call(q + offset * 1e-6, v - offset * 2e-6))
            )
    validation = None
    if len(calls) == 2:
        checks = []
        for a, b in zip(snapshots["current"], snapshots["recursive"], strict=True):
            error = np.linalg.norm(a - b, axis=-1)
            norm = np.linalg.norm(a, axis=-1)
            relative = error / np.maximum(norm, 1e-30)
            checks.append(
                {
                    "max_relative_l2_error": float(np.max(relative)),
                    "median_relative_l2_error": float(np.median(relative)),
                    "max_abs_error": float(np.max(np.abs(a - b))),
                    "worst_row": int(np.argmax(relative)),
                    "failed_rows": int(
                        np.count_nonzero(
                            ~np.isfinite(error)
                            | (error > 1e-10 * np.sqrt(a.shape[-1]) + 1e-7 * norm)
                        )
                    ),
                }
            )
        validation = {
            "relative_l2_tolerance": 1e-7,
            "absolute_rms_tolerance": 1e-10,
            "endpoints": checks,
            "passed": all(c["failed_rows"] == 0 for c in checks),
        }
    for label in calls:
        for _ in range(3):
            jax.block_until_ready(calls[label](q, v))
            jax.block_until_ready(loops[label](q, v))
    before_timing = gpu_state()
    loop_samples = {label: [] for label in calls}
    api_samples = {label: [] for label in calls}
    for repeat in range(args.repeats):
        for label in order if repeat % 2 == 0 else reversed(order):
            if label not in calls:
                continue
            start = time.perf_counter_ns()
            result = jax.block_until_ready(loops[label](q, v))
            loop_samples[label].append(
                (time.perf_counter_ns() - start) / args.iterations / 1e6
            )
            start = time.perf_counter_ns()
            for _ in range(5):
                result = jax.block_until_ready(calls[label](q, v))
            api_samples[label].append((time.perf_counter_ns() - start) / 5 / 1e6)
    after_timing = gpu_state()
    for label in calls:
        if not all(np.isfinite(x).all() for x in snapshots[label]):
            records[label]["status"] = "nonfinite"
        else:
            records[label]["status"] = "ok"
        median = statistics.median(loop_samples[label])
        records[label].update(
            {
                "batch_ms": median,
                "us_per_environment": median * 1000 / args.batch,
                "environments_per_second": args.batch * 1000 / median,
                "samples_batch_ms": loop_samples[label],
                "batch_ms_p25": float(np.percentile(loop_samples[label], 25)),
                "batch_ms_p75": float(np.percentile(loop_samples[label], 75)),
                "synchronous_api_batch_ms": statistics.median(api_samples[label]),
                "api_samples_batch_ms": api_samples[label],
            }
        )
    diagnostics = None
    if validation is not None and not validation["passed"]:
        endpoint = max(
            range(2), key=lambda k: validation["endpoints"][k]["max_relative_l2_error"]
        )
        index = validation["endpoints"][endpoint]["worst_row"]
        offset = (0, args.iterations - 1)[endpoint]
        qi, vi = q[index] + offset * 1e-6, v[index] - offset * 2e-6
        m, c, g = model.dynamics_terms(qi, vi, backend="jax")
        rhs = (
            model.actuation_force(
                qi, jnp.zeros(model.num_actuators), qd=vi, backend="jax"
            )
            - c
            - g
            - model.elastic_force(qi)
            - model.damping_matrix(qi) @ vi
        )
        m, rhs = np.asarray(m), np.asarray(rhs)
        diagnostics = {
            "endpoint": endpoint,
            "row": index,
            "mass_condition_number": float(np.linalg.cond(m)),
            "scaled_residuals": {},
        }
        for label in calls:
            a = snapshots[label][endpoint][
                index,
                model.num_coordinates : model.num_coordinates + model.num_velocities,
            ]
            diagnostics["scaled_residuals"][label] = float(
                np.linalg.norm(m @ a - rhs)
                / (np.linalg.norm(m) * np.linalg.norm(a) + np.linalg.norm(rhs))
            )
    result = {
        "case": args.case,
        "batch_size": args.batch,
        "dofs": model.num_velocities,
        "segments": model.num_segments,
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "device": jax.devices()[0].device_kind,
        "implementations": records,
        "validation": validation,
        "diagnostics": diagnostics,
        "gpu_before_timing": before_timing,
        "gpu_after_timing": after_timing,
        "speedup": records["current"]["batch_ms"] / records["recursive"]["batch_ms"]
        if len(calls) == 2
        else None,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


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
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 64, 256, 1024])
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--buffer-limit-gib", type=float, default=11)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--batch", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--reverse-order", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (
        min(args.batches) < 1
        or min(args.iterations, args.repeats) < 1
        or args.buffer_limit_gib <= 0
    ):
        parser.error(
            "batch sizes, iterations, repeats and buffer budget must be positive"
        )
    if args.worker:
        worker(args)
        return
    sources = (
        "src/soromox/systems/gvs/core.py",
        "src/soromox/systems/gvs/recursive.py",
        "tools/benchmarks/benchmark_gvs_recursive.py",
        "tools/benchmarks/benchmark_gvs_recursive_gpu.py",
    )
    gpu = gpu_state()
    environment = {
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "source_sha256": {
            p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources
        },
        "python": platform.python_version(),
        "gpu_name": gpu["name"],
        "driver": gpu["driver_version"],
        "gpu_total_mib": float(gpu["memory.total"]),
        "float64": True,
        "iterations": args.iterations,
        "repeats": args.repeats,
        "buffer_limit_gib": args.buffer_limit_gib,
        "environment_variables": {
            key: os.environ.get(key, "")
            for key in (
                "JAX_PLATFORMS",
                "CUDA_VISIBLE_DEVICES",
                "XLA_FLAGS",
                "XLA_PYTHON_CLIENT_PREALLOCATE",
                "XLA_PYTHON_CLIENT_MEM_FRACTION",
            )
        },
        "persistent_compilation_cache": False,
    }
    data = {"environment": environment, "results": []}
    if args.resume and args.output.exists():
        data = json.loads(args.output.read_text())
        if data["environment"] != environment:
            raise ValueError("Resume requires identical sources and settings")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gvs-gpu-") as directory:
        for case in args.cases:
            for batch in args.batches:
                if any(
                    r["case"] == case and r["batch_size"] == batch
                    for r in data["results"]
                ):
                    continue
                print(f"Running {case} batch={batch}", flush=True)
                baseline_gpu = gpu_state()
                output = Path(directory) / "result.json"
                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--case",
                    case,
                    "--batch",
                    str(batch),
                    "--iterations",
                    str(args.iterations),
                    "--repeats",
                    str(args.repeats),
                    "--buffer-limit-gib",
                    str(args.buffer_limit_gib),
                    "--output",
                    str(output),
                ]
                if len(data["results"]) % 2:
                    command.append("--reverse-order")
                started = time.perf_counter()
                process = subprocess.run(
                    command, capture_output=True, text=True, timeout=1200
                )
                if process.returncode:
                    result = {
                        "case": case,
                        "batch_size": batch,
                        "status": "worker_error",
                        "stderr": process.stderr[-10000:],
                        "returncode": process.returncode,
                    }
                    print(f"Worker failed: {process.stderr[-2000:]}", flush=True)
                else:
                    result = json.loads(output.read_text())
                    print(
                        f"Completed {case} batch={batch}: speedup={result['speedup']}; agreement={result['validation']}",
                        flush=True,
                    )
                result["gpu_before_worker"] = baseline_gpu
                result["gpu_after_worker"] = gpu_state()
                result["worker_wall_seconds"] = time.perf_counter() - started
                data["results"].append(result)
                args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
