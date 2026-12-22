"""Public utils API."""

from typing import TYPE_CHECKING

from soromox._lazy import lazy_exports

if TYPE_CHECKING:
    from .array_math import *  # noqa: F403
    from .diagnostics import *  # noqa: F403
    from .dof import *  # noqa: F403
    from .geometry import *  # noqa: F403
    from .integration import *  # noqa: F403
    from .lie_algebra import *  # noqa: F403
    from .numerical_jacobian import *  # noqa: F403
    from .numerics import *  # noqa: F403
    from .tolerance import *  # noqa: F403

__all__, __getattr__, __dir__ = lazy_exports(
    __name__,
    {
        ".array_math": ["blk_diag", "blk_concat", "broadcast_leading_axes"],
        ".diagnostics": [
            "nonfinite_leaves",
            "format_nonfinite_report",
            "assert_all_finite",
            "is_all_finite",
        ],
        ".dof": ["build_active_dof_basis"],
        ".geometry": ["errors", "poses", "rotations"],
        ".integration": [
            "gauss_quadrature",
            "scale_gaussian_quadrature",
            "scale_interior_gaussian_quadrature",
        ],
        ".lie_algebra": [
            "constant_strain",
            "jacobian_coefficients",
            "se2",
            "se3",
            "so2",
            "so3",
        ],
        ".numerical_jacobian": ["approx_derivative"],
        ".numerics": [
            "eps_for_dtype",
            "safe_sqrt",
            "safe_norm",
            "safe_divide",
            "safe_normalize",
        ],
        ".tolerance": ["Tolerance"],
    },
)
