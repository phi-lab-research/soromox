"""Isolated CPU memory and state-derivative benchmarks for GVS assembly.

Each implementation/case/operation/mode runs in a fresh subprocess pinned to
one CPU. The parent samples RSS; XLA reports executable buffer requirements.
JVP/VJP timings include the primal and one derivative product, not a full
Jacobian. Run with PYTHONPATH=src and JAX_PLATFORMS=cpu.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import selectors
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# Keep the monitoring parent free of JAX and its thread pools.
CASES = ("eight_links", "mixed", "long16", "long32", "long64")
ROOT = Path(__file__).resolve().parents[2]


def emit(stage, **values):
    print(json.dumps({"stage": stage, **values}), flush=True)


def worker(args):
    os.sched_setaffinity(0, {args.cpu})
    emit("setup")
    import jax
    import jax.numpy as jnp
    import numpy as np
    from benchmark_gvs_recursive import CASES as MODEL_CASES
    from benchmark_gvs_recursive import compile_loop, make_model, state

    from soromox.systems.gvs import recursive

    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)
    if jax.default_backend() != "cpu":
        raise RuntimeError("Use JAX_PLATFORMS=cpu")
    MODEL_CASES.update(
        long16=(16, 2, 7, False, False),
        long32=(32, 2, 7, False, False),
        long64=(64, 1, 5, False, False),
    )
    model = make_model(args.case)
    q, v = state(model)

    def base(q, v):
        if args.operation == "terms":
            if args.implementation == "current":
                return model.dynamics_terms(q, v, backend="jax")
            return recursive.dynamics_terms(model, q, v)
        if args.implementation == "current":
            return model.forward_dynamics(0.0, model.pack_state(q, v), backend="jax")
        return recursive.forward_dynamics(model, 0.0, model.pack_state(q, v))

    tq = jnp.cos(jnp.arange(q.size) + 0.2) / jnp.sqrt(q.size)
    tv = jnp.sin(jnp.arange(v.size) + 0.4) / jnp.sqrt(v.size)
    output_shapes = jax.eval_shape(base, q, v)
    cotangent = jax.tree.map(
        lambda x: jnp.sin(jnp.arange(x.size).reshape(x.shape) + 0.7) / jnp.sqrt(x.size),
        output_shapes,
    )
    if args.mode == "primal":
        fn = base
    elif args.mode == "jvp":

        def fn(q, v):
            return jax.jvp(base, (q, v), (tq, tv))
    else:

        def fn(q, v):
            value, pullback = jax.vjp(base, q, v)
            return value, pullback(cotangent)

    emit("scalar_compile")
    start = time.perf_counter()
    compiled = jax.jit(fn).lower(q, v).compile()
    compile_seconds = time.perf_counter() - start

    def memory(executable):
        analysis = executable.memory_analysis()
        fields = (
            "argument_size_in_bytes",
            "output_size_in_bytes",
            "temp_size_in_bytes",
            "alias_size_in_bytes",
            "generated_code_size_in_bytes",
        )
        result = {field: int(getattr(analysis, field)) for field in fields}
        result["buffer_total_bytes"] = (
            result["argument_size_in_bytes"]
            + result["output_size_in_bytes"]
            + result["temp_size_in_bytes"]
            - result["alias_size_in_bytes"]
        )
        return result

    scalar_memory = memory(compiled)
    emit("scalar_execution")
    snapshots = []
    # Include a second state so the comparison is not confined to one point.
    for scale in (1.0, 0.7):
        value = jax.block_until_ready(compiled(q * scale, v * scale))
        snapshots.extend(np.asarray(x) for x in jax.tree.leaves(value))
    np.savez(args.output.with_suffix(".npz"), *snapshots)
    scalar_samples = []
    for _ in range(3):
        jax.block_until_ready(compiled(q, v))
    for _ in range(args.repeats):
        start = time.perf_counter_ns()
        for _ in range(10):
            jax.block_until_ready(compiled(q, v))
        scalar_samples.append((time.perf_counter_ns() - start) / 10 / 1000)
    emit("loop_compile")
    loop, loop_compile_seconds = compile_loop(fn, q, v, args.iterations)
    loop_memory = memory(loop)
    emit("loop_execution")
    for _ in range(3):
        jax.block_until_ready(loop(q, v))
    samples = []
    for _ in range(args.repeats):
        start = time.perf_counter_ns()
        result = jax.block_until_ready(loop(q, v))
        samples.append((time.perf_counter_ns() - start) / args.iterations / 1000)
    if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(result)):
        raise AssertionError("Non-finite benchmark output")
    record = {
        "case": args.case,
        "operation": args.operation,
        "mode": args.mode,
        "implementation": args.implementation,
        "dofs": model.num_velocities,
        "segments": model.num_segments,
        "quadrature": [s.num_gauss_points for s in model.structure.segments],
        "compile_seconds": compile_seconds,
        "loop_compile_seconds": loop_compile_seconds,
        "loop_us": statistics.median(samples),
        "samples_us": samples,
        "call_us": statistics.median(scalar_samples),
        "call_samples_us": scalar_samples,
        "scalar_memory": scalar_memory,
        "loop_memory": loop_memory,
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * 1024,
        "jax": jax.__version__,
        "affinity": sorted(os.sched_getaffinity(0)),
    }
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    emit("done")


def run_worker(args, case, operation, mode, implementation, directory):
    output = directory / f"{case}-{operation}-{mode}-{implementation}.json"
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--case",
        case,
        "--operation",
        operation,
        "--mode",
        mode,
        "--implementation",
        implementation,
        "--iterations",
        str(args.iterations),
        "--repeats",
        str(args.repeats),
        "--cpu",
        str(args.cpu),
        "--output",
        str(output),
    ]
    stage = "startup"
    rss = {}
    started = time.perf_counter()
    with output.with_suffix(".log").open("w+") as errors:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)
        try:
            while process.poll() is None:
                for key, _ in selector.select(timeout=0.005):
                    line = key.fileobj.readline()
                    if line:
                        stage = json.loads(line)["stage"]
                try:
                    resident = int(
                        Path(f"/proc/{process.pid}/statm").read_text().split()[1]
                    ) * os.sysconf("SC_PAGE_SIZE")
                    stats = rss.setdefault(
                        stage, {"first_bytes": resident, "peak_bytes": 0}
                    )
                    stats["peak_bytes"] = max(stats["peak_bytes"], resident)
                except FileNotFoundError:
                    pass
                if time.perf_counter() - started > args.worker_timeout:
                    process.kill()
                    raise TimeoutError(f"Worker exceeded {args.worker_timeout}s")
            if process.returncode:
                errors.seek(0)
                raise RuntimeError(errors.read()[-12000:])
        finally:
            selector.close()
            process.stdout.close()
            if process.poll() is None:
                process.kill()
            process.wait()
    record = json.loads(output.read_text())
    record["sampled_rss_by_stage"] = rss
    record["worker_wall_seconds"] = time.perf_counter() - started
    return record, output.with_suffix(".npz")


def compare(left, right, operation):
    import numpy as np

    relative_tolerance = 1.0e-8 if operation == "terms" else 1.0e-7
    leaves = []
    with np.load(left) as a, np.load(right) as b:
        assert a.files == b.files
        for name in a.files:
            x, y = a[name], b[name]
            difference = np.linalg.norm((x - y).ravel())
            norm = np.linalg.norm(x.ravel())
            tolerance = 1.0e-10 * np.sqrt(x.size) + relative_tolerance * norm
            leaves.append(
                {
                    "max_abs_error": float(np.max(np.abs(x - y))),
                    "relative_l2_error": float(difference / max(norm, 1.0e-30)),
                    "passed": bool(np.isfinite(difference) and difference <= tolerance),
                }
            )
    return {
        "passed": all(leaf["passed"] for leaf in leaves),
        "relative_l2_tolerance": relative_tolerance,
        "absolute_rms_tolerance": 1.0e-10,
        "leaf_order": "state 1 then state 2; primal leaves then derivative leaves",
        "leaves": leaves,
    }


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
    parser.add_argument(
        "--operations",
        nargs="+",
        choices=("terms", "forward"),
        default=["terms", "forward"],
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("primal", "jvp", "vjp"),
        default=["primal", "jvp", "vjp"],
    )
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--cpu", type=int, default=0)
    parser.add_argument("--worker-timeout", type=int, default=900)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument(
        "--operation", choices=("terms", "forward"), help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--mode", choices=("primal", "jvp", "vjp"), help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--implementation", choices=("current", "recursive"), help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if args.iterations < 1 or args.repeats < 1:
        parser.error("iterations and repeats must be positive")
    if args.worker:
        worker(args)
        return
    sources = (
        "src/soromox/systems/gvs/core.py",
        "src/soromox/systems/gvs/recursive.py",
        "tools/benchmarks/benchmark_gvs_recursive.py",
        "tools/benchmarks/benchmark_gvs_recursive_ad.py",
    )
    environment = {
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "source_sha256": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in sources
        },
        "cpu": next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "python": platform.python_version(),
        "cpu_core": args.cpu,
        "float64": True,
        "iterations": args.iterations,
        "repeats": args.repeats,
        "rss_sample_period_seconds": 0.005,
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "persistent_compilation_cache": False,
    }
    data = {"environment": environment, "results": []}
    if args.resume and args.output.exists():
        data = json.loads(args.output.read_text())
        if data["environment"] != environment:
            raise ValueError("Resume requires identical sources and environment")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gvs-ad-benchmark-") as temporary:
        for case in args.cases:
            for operation in args.operations:
                for mode in args.modes:
                    key = {"case": case, "operation": operation, "mode": mode}
                    if any(
                        all(r[k] == v for k, v in key.items()) for r in data["results"]
                    ):
                        continue
                    records, snapshots = {}, {}
                    # Alternate which implementation gets the first process.
                    order = (
                        ("current", "recursive")
                        if len(data["results"]) % 2 == 0
                        else ("recursive", "current")
                    )
                    for implementation in order:
                        print(
                            f"Running {case} {operation} {mode} {implementation}",
                            flush=True,
                        )
                        records[implementation], snapshots[implementation] = run_worker(
                            args, case, operation, mode, implementation, Path(temporary)
                        )
                    validation = compare(
                        snapshots["current"], snapshots["recursive"], operation
                    )
                    result = {
                        **key,
                        "implementations": records,
                        "validation": validation,
                        "speedup": records["current"]["loop_us"]
                        / records["recursive"]["loop_us"],
                    }
                    data["results"].append(result)
                    args.output.write_text(json.dumps(data, indent=2) + "\n")
                    print(
                        f"Completed {case} {operation} {mode}: {result['speedup']:.2f}x; agreement={validation['passed']}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
