"""Rebuild the hollow ellipse data shared by JAX and Warp.

From the repository root, run either command with NumPy and SciPy installed.

    python -m tools.ellipse.generate_reduction
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m tools.ellipse.generate_surrogate --workers 4

Each command replaces its own coefficient file in src/soromox/systems/components.
"""
