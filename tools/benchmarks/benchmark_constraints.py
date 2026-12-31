"""Compare free and constrained forward dynamics and fixed step rollouts.

Run from the checkout with the selected backend installed, for example
`python -m tools.benchmarks.benchmark_constraints warp --device cuda:0`.
Times exclude setup, compilation and graph capture. Each repetition alternates
the order of the two workloads and waits for completion on the selected device.
"""

import argparse
import json
from collections.abc import Callable
from statistics import median
from time import perf_counter
from typing import Any

import numpy as np

import soromox as smx
from soromox import model as sm
from soromox.execution.arrays import Parameters, State
from tests.cases.mechanisms import rotary_stage, uniform_rod

try:
    import jax
except ImportError:
    jax = None

try:
    import warp as wp
except ImportError:
    wp = None


def _model(case: str, constrained: bool) -> sm.Model:
    """Build the same mechanism with and without the constraint.

    Args:
        case: Pinned rod or turntable with a separated or crossing bound.
        constrained: Whether to include the point closure or coordinate stop.

    Returns:
        Discretized mechanism in its reference configuration.
    """
    if case == "pin":
        rod = uniform_rod("rod", 0.2)
        spec = sm.ModelSpec(rod, root_joint=sm.JointSpec.free())
        if constrained:
            anchor = sm.world_frame.offset(sm.Transform(xyz=(0.2, 0.0, 0.0)))
            spec = spec.constrain("pin", anchor, rod.tip, kind="point")
        return spec.build(
            spatial_discretization=sm.GVS.legendre(
                order=1, strain_components=("kappa_y", "kappa_z")
            )
        )
    spec = rotary_stage()
    if constrained:
        stop = sm.CoordinateConstraint(
            "stop", spec.joints[1].coordinate(), 0.0, relation="upper"
        )
        spec = spec.with_constraints(stop)
    return spec.build()


def _prepare(args: argparse.Namespace, constrained: bool) -> tuple:
    """Prepare physical fields and the starting state for a matched run.

    Args:
        args: Benchmark options.
        constrained: Include constraint equations in the runtime.

    Returns:
        Runtime, physical fields, initial state and bound integration method.
    """
    options = {}
    if args.backend == "warp" and args.device == "cpu":
        options["num_threads"] = args.num_threads
    runtime = _model(args.case, constrained).prepare(
        backend=args.backend,
        device=args.device,
        num_worlds=args.worlds,
        dtype="float64",
        forward_dynamics_solver=args.solver,
        **options,
    )
    params = runtime.parameters()
    dt = 1e-4
    if args.case == "pin":
        state = runtime.state(params)
    else:
        q = np.zeros((args.worlds, 2))
        q[:, 1] = (
            -dt * np.linspace(0.25, 0.75, args.worlds)
            if args.case == "crossing"
            else -0.1
        )
        state = runtime.state(
            params,
            q=runtime.import_arrays(q),
            v=runtime.import_arrays(np.tile([0.0, 1.0], (args.worlds, 1))),
        )
    method = (
        smx.LinearlyImplicitEuler()
        if args.integrator == "linearly-implicit"
        else smx.SemiImplicitEuler()
    )
    return runtime, params, state, runtime.integrator(method, dt=dt)


def _prepare_call(inputs: tuple, operation: str, steps: int) -> Callable:
    """Warm up execution and check the numerical result before timing.

    Args:
        inputs: Runtime, parameters, initial state and bound solver.
        operation: Forward dynamics or rollout.
        steps: Number of integration intervals per rollout.

    Returns:
        A synchronized call that retains its input and output buffers.
    """
    runtime, params, state, solver = inputs

    def evaluate(physical: Parameters, initial: State) -> Any:
        """Evaluate the selected operation with device diagnostics.

        Args:
            physical: Model parameters.
            initial: Common initial configuration and velocity.

        Returns:
            Output and per-world diagnostics.
        """
        if operation == "forward_dynamics":
            return runtime.forward_dynamics(physical, initial, errors="return")
        return solver.rollout(
            physical, initial, duration=steps * solver.dt, errors="return"
        )

    if runtime.backend == "jax":
        compiled = jax.jit(evaluate) if operation == "forward_dynamics" else evaluate

        def call() -> Any:
            """Wait for the JAX result after device execution.

            Returns:
                Output and per-world diagnostics.
            """
            return jax.block_until_ready(compiled(params, state))
    elif runtime.device.is_cuda:
        evaluate(params, state)[1].raise_if_failed()
        wp.synchronize_device(runtime.device)
        with wp.ScopedCapture(device=runtime.device) as capture:
            result = evaluate(params, state)

        def call() -> Any:
            """Wait for the output buffers after CUDA graph replay.

            Returns:
                Output and per-world diagnostics.
            """
            wp.capture_launch(capture.graph)
            wp.synchronize_device(runtime.device)
            return result
    else:

        def call() -> Any:
            """Wait for the synchronous Warp CPU result.

            Returns:
                Output and per-world diagnostics.
            """
            return evaluate(params, state)

    for _ in range(3):
        output, status = call()
        status.raise_if_failed()
    if operation == "rollout" and runtime.has_constraints:
        rows = runtime.constraint_equations(params, output.continuation.state).values
        if runtime.backend == "warp":
            gap, speed = rows.position_error.numpy(), rows.velocity_error.numpy()
        else:
            gap, speed = (
                np.asarray(rows.position_error),
                np.asarray(rows.velocity_error),
            )
        if gap.shape[1] == 1:
            gap, speed = (
                np.minimum(gap, 0),
                np.where(gap <= 1e-10, np.minimum(speed, 0), 0),
            )
        np.testing.assert_allclose([gap, speed], 0.0, atol=1e-8)
    return call


def main() -> None:
    """Report median latencies in milliseconds and the constraint slowdown.

    Returns:
        None. Print one JSON record per operation.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("jax", "warp"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--case", choices=("pin", "separated", "crossing"), default="pin"
    )
    parser.add_argument("--solver", choices=("dense", "recursive"), default="dense")
    parser.add_argument(
        "--integrator",
        choices=("linearly-implicit", "semi-implicit"),
        default="linearly-implicit",
    )
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    if min(args.steps, args.repeats, args.worlds, args.num_threads) < 1:
        parser.error("Counts must be positive")
    if args.backend == "jax":
        if jax is None:
            parser.error("Install the JAX extra")
        jax.config.update("jax_enable_x64", True)
    elif wp is None:
        parser.error("Install the Warp extra")
    else:
        wp.init()
        wp.set_device(args.device)
    inputs = [_prepare(args, enabled) for enabled in (False, True)]
    for operation in ("forward_dynamics", "rollout"):
        calls = [_prepare_call(data, operation, args.steps) for data in inputs]
        samples = [[], []]
        for repeat in range(args.repeats):
            for index in (0, 1) if repeat % 2 == 0 else (1, 0):
                start = perf_counter()
                _, status = calls[index]()
                samples[index].append(1e3 * (perf_counter() - start))
                status.raise_if_failed()
        free, constrained = map(median, samples)
        print(
            json.dumps(
                dict(
                    **vars(args),
                    operation=operation,
                    free_ms=free,
                    constrained_ms=constrained,
                    slowdown=constrained / free,
                )
            )
        )


if __name__ == "__main__":
    main()
