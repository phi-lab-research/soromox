"""Compare steady Warp motion kernels across revisions via PYTHONPATH.

Run this file against each source tree with the same device and batch size.
The angular components are Gaussian with the reported standard deviation.
Each sample times three launches followed by device synchronization.
With --backward, time only the adjoint launches with fixed output seeds.
Gradients accumulate in the input buffers between launches.
"""

import argparse
import time

import numpy as np
import warp as wp

from soromox.execution.warp.common import se2, se3
from soromox.execution.warp.common.se3 import Vec6d

# Older checkouts provide the same two operations in se3.
if hasattr(se3, "_left_coefficients"):
    spatial_coefficients = se3._left_coefficients
    spatial_derivatives = se3._left_coefficient_x_derivatives
else:
    from soromox.execution.warp.common.jacobian_coefficients import (
        spatial_left_jacobian_coefficients as spatial_coefficients,
    )
    from soromox.execution.warp.common.jacobian_coefficients import (
        spatial_left_jacobian_derivatives as spatial_derivatives,
    )


@wp.kernel
def _planar(
    twists: wp.array[wp.vec3d], rates: wp.array[wp.vec3d], out: wp.array[wp.vec3d]
):
    """Accumulate the transported velocity and convective acceleration."""
    i = wp.tid()
    _, _, velocity, bias = se2._constant_strain_operators(
        twists[i], rates[i], wp.float64(1.0), wp.float64(0.0), wp.float64(0.0)
    )
    out[i] = velocity + bias


@wp.kernel
def _spatial(twists: wp.array[Vec6d], rates: wp.array[Vec6d], out: wp.array[Vec6d]):
    """Apply the spatial tangent and its time derivative to a twist rate."""
    i = wp.tid()
    w = twists[i]
    v = rates[i]
    x = w[0] * w[0] + w[1] * w[1] + w[2] * w[2]
    dx = wp.float64(2.0) * (w[0] * v[0] + w[1] * v[1] + w[2] * v[2])
    c = spatial_coefficients(x)
    out[i] = se3._left_action(w, v, c) + se3._left_total_derivative_action(
        w, v, v, Vec6d(), c, spatial_derivatives(x) * dx
    )


def main():
    """Report median launch time and quartiles, excluding compilation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32768)
    parser.add_argument("--backward", action="store_true", help="Time the reverse pass")
    args = parser.parse_args()
    wp.init()
    for op, typ, dim in [(_planar, wp.vec3d, 3), (_spatial, Vec6d, 6)]:
        for magnitude in (0.01, 0.2, 1.0):
            rng = np.random.default_rng(1)
            x = rng.normal(size=(args.batch_size, dim))
            x[:, : dim // 2] *= magnitude
            inputs = [
                wp.array(values, dtype=typ, device=args.device)
                for values in (x, rng.normal(size=x.shape))
            ]
            out = wp.empty(args.batch_size, dtype=typ, device=args.device)
            options = {}
            if args.backward:
                wp.launch(
                    op,
                    dim=args.batch_size,
                    inputs=inputs,
                    outputs=[out],
                    device=args.device,
                )
                options = {
                    "adjoint": True,
                    "adj_inputs": [wp.zeros_like(a) for a in inputs],
                    "adj_outputs": [wp.ones_like(out)],
                }
            times = []
            for _ in range(38):
                start = time.perf_counter()
                for _ in range(3):
                    wp.launch(
                        op,
                        dim=args.batch_size,
                        inputs=inputs,
                        outputs=[out],
                        device=args.device,
                        **options,
                    )
                wp.synchronize_device(args.device)
                times.append((time.perf_counter() - start) * 1e6 / 3)
            for result in [out, *options.get("adj_inputs", [])]:
                if not np.isfinite(result.numpy()).all():
                    raise ValueError("Motion kernel produced nonfinite values")
            q1, median, q3 = np.percentile(times[5:], [25, 50, 75])
            print(
                f"{dim}D sigma={magnitude} median={median:.2f} us IQR=[{q1:.2f}, {q3:.2f}]"
            )


if __name__ == "__main__":
    main()
