"""Warp maps with fixed coefficients stored once in read-only memory.

Native constexpr tables avoid copying coefficient matrices to every CUDA
thread's local memory. Forward and reverse recurrences use bounded workspace.
"""

import numpy as np
import warp as wp


def _coefficient_matrix(coefficients: np.ndarray) -> np.ndarray:
    """Copy and validate a constant matrix before inserting native literals.

    Args:
        coefficients: Candidate coefficient matrix.

    Returns:
        Finite, nonempty FP64 matrix owned by the caller.

    Raises:
        ValueError: If the input is not a finite, nonempty matrix.
    """
    result = np.array(coefficients, dtype=np.float64, copy=True)
    if result.ndim != 2 or 0 in result.shape or not np.isfinite(result).all():
        raise ValueError("Coefficients must be a finite, nonempty matrix")
    return result


def chebyshev_function(coefficients: np.ndarray) -> wp.Function:
    """Build Clenshaw evaluation with an analytic scalar-input adjoint.

    Args:
        coefficients: Finite matrix (degree + 1, outputs) of Chebyshev coefficients.

    Returns:
        FP64 Warp function mapping one scalar to an output vector.
    """
    coefficients = _coefficient_matrix(coefficients)
    degree, size = coefficients.shape
    Vector = wp.types.vector(length=size, dtype=wp.float64)

    literals = ",".join(format(float(x), ".17g") for x in coefficients.ravel())
    declaration = f"static constexpr double c[{degree * size}] = {{{literals}}};"
    snippet = (
        declaration
        + f"""
        wp::vec_t<{size}, wp::float64> result;
#if defined(__CUDA_ARCH__)
        for (int j=0; j<{size}; ++j) {{
            double previous=0.0, current=0.0;
            for (int k={degree - 1}; k>0; --k) {{
                const double next=2.0*z*current-previous+c[k*{size}+j];
                previous=current; current=next;
            }}
            result[j]=z*current-previous+c[j];
        }}
#else
        // Contiguous coefficient rows permit SIMD across the output series.
        double previous[{size}]={{}}, current[{size}]={{}};
        for (int k={degree - 1}; k>0; --k) {{
            for (int j=0; j<{size}; ++j) {{
                const double next=2.0*z*current[j]-previous[j]+c[k*{size}+j];
                previous[j]=current[j]; current[j]=next;
            }}
        }}
        for (int j=0; j<{size}; ++j)
            result[j]=z*current[j]-previous[j]+c[j];
#endif
        return result;
    """
    )
    adjoint = (
        declaration
        + f"""
        for (int j=0; j<{size}; ++j) {{
            double previous=0.0, current=0.0, dp=0.0, dc=0.0;
            for (int k={degree - 1}; k>0; --k) {{
                const double next=2.0*z*current-previous+c[k*{size}+j];
                const double dn=2.0*current+2.0*z*dc-dp;
                previous=current; current=next; dp=dc; dc=dn;
            }}
            adj_z+=adj_ret[j]*(current+z*dc-dp);
        }}
    """
    )

    @wp.func_native(snippet, adj_snippet=adjoint)
    def polynomial(z: wp.float64) -> Vector:
        """Evaluate fixed Chebyshev coefficients in read-only device memory.

        Args:
            z: Scalar polynomial coordinate.

        Returns:
            Vector of polynomial values.
        """
        ...

    return polynomial


def linear_function(coefficients: np.ndarray) -> wp.Function:
    """Build a differentiable linear map with a fixed coefficient matrix.

    Args:
        coefficients: Finite matrix (inputs, outputs), held fixed during differentiation.

    Returns:
        FP64 Warp function computing the row-vector product x @ coefficients.
    """
    coefficients = _coefficient_matrix(coefficients)
    rows, columns = coefficients.shape
    Input = wp.types.vector(length=rows, dtype=wp.float64)
    Output = wp.types.vector(length=columns, dtype=wp.float64)
    literals = ",".join(format(float(x), ".17g") for x in coefficients.ravel())
    declaration = f"static constexpr double c[{rows * columns}] = {{{literals}}};"
    forward = (
        declaration
        + f"""
        wp::vec_t<{columns}, wp::float64> result(0.0);
        for (int i=0; i<{rows}; ++i)
            for (int j=0; j<{columns}; ++j)
                result[j]+=x[i]*c[i*{columns}+j];
        return result;
    """
    )
    backward = (
        declaration
        + f"""
        for (int i=0; i<{rows}; ++i)
            for (int j=0; j<{columns}; ++j)
                adj_x[i]+=adj_ret[j]*c[i*{columns}+j];
    """
    )

    @wp.func_native(forward, adj_snippet=backward)
    def linear(x: Input) -> Output:
        """Apply the fixed map without per-thread copies of its coefficients.

        Args:
            x: Input vector.

        Returns:
            The vector x @ coefficients.
        """
        ...

    return linear
