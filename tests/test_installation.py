"""Check public imports and the contents of isolated wheel installations.

Run as a script with Python -I and the selected extra to test without pytest.
"""

import subprocess
import sys
from importlib import import_module, metadata
from pathlib import Path

# Check the actual resolved environment, including transitive dependencies.
JAX = {"jax", "equinox", "scipy"}
EXTRAS = {
    "core": set(),
    "test": {"pytest"},
    "jax": JAX,
    "warp": {"warp-lang"},
    "diffrax": JAX | {"diffrax"},
    "legacy": JAX | {"diffrax", "slsqp-jax"},
    "usd": {"usd-core"},
}


def check_imports():
    """Exercise discovery and configuration in a fresh interpreter."""
    import soromox as smx
    from soromox.execution import GVSBackendParams

    assert smx.__version__ == metadata.version("soromox")
    assert GVSBackendParams.__module__ == "soromox.execution.config"
    assert not smx.custom_jvp_enabled()
    forbidden = {
        "jax",
        "equinox",
        "diffrax",
        "warp",
        "scipy",
        "optax",
        "pxr",
        "slsqp_jax",
    }
    loaded = forbidden.intersection(sys.modules)
    assert not loaded, loaded


def test_imports_in_fresh_interpreter():
    """Run even if another test already initialized the numerical libraries."""
    subprocess.run([sys.executable, __file__], check=True)


def check_wheel(extra: str):
    """Validate each installation before explicitly loading its selected feature."""
    import soromox as smx

    assert Path(smx.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    expected = EXTRAS[extra]
    tracked = set.union(*EXTRAS.values(), {"optax", "matplotlib", "open3d", "viser"})
    installed = {
        dist.name.lower().replace("_", "-") for dist in metadata.distributions()
    }
    assert "numpy" in installed
    assert installed & tracked == expected, (installed & tracked, expected)
    if extra == "jax":
        import_module("soromox.utils.numerics")
        assert "diffrax" not in sys.modules
    if extra == "warp":
        import_module("soromox.execution.warp.rod.strain")
        assert "warp" in sys.modules and "jax" not in sys.modules
    if extra == "legacy":
        # These modules must also work as the first numerical import.
        for module in ("actuation", "execution.dispatch", "control", "systems"):
            subprocess.run(
                [sys.executable, "-I", "-c", f"import soromox.{module}"],
                check=True,
            )
    if extra == "usd":
        import_module("pxr.Usd")
    if "diffrax" in expected:
        from soromox.simulation import SemiImplicitEuler
        from soromox.systems import GVS

        assert SemiImplicitEuler and GVS
        assert "warp" not in sys.modules


if __name__ == "__main__":
    check_imports()
    if len(sys.argv) > 1:
        check_wheel(sys.argv[1])
