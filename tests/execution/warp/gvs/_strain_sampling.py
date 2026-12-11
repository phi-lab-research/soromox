"""Expose the production native sampler at explicit points for reference tests."""

import warp as wp

from soromox.execution.warp.gvs.strain_parameterization import (
    GVSStrainData,
    strain_sample,
)


@wp.kernel
def sample_strain_motion(
    data: GVSStrainData,
    q: wp.array2d[wp.float64],
    velocity: wp.array2d[wp.float64],
    points: wp.array[wp.float64],
    length: wp.float64,
    output: wp.array3d[wp.float64],
):
    point = wp.tid()
    sample = strain_sample(data, 0, points[point], q, velocity, 0, length)
    for row in range(3):
        for component in range(6):
            output[point, row, component] = sample[row, component]
