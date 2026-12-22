"""Check registry requirements that Twine's metadata validation does not enforce."""

import tomllib
from pathlib import Path

from packaging.requirements import Requirement


def test_published_dependencies_do_not_use_direct_urls():
    project = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    )["project"]
    requirements = list(project.get("dependencies", []))
    for extra in project.get("optional-dependencies", {}).values():
        requirements.extend(extra)
    direct_urls = [item for item in requirements if Requirement(item).url is not None]
    assert not direct_urls, f"PyPI rejects direct URL dependencies: {direct_urls}"


def test_docs_and_rendering_are_independent_of_numerical_backends() -> None:
    """Keep numerical dependencies out of the documentation and viewer extras."""
    extras = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    )["project"]["optional-dependencies"]
    numerical = {
        Requirement(item).name
        for backend in ("jax", "warp")
        for item in extras[backend]
    }
    for extra in ("docs", "rendering"):
        packages = {Requirement(item).name for item in extras[extra]}
        assert packages.isdisjoint(numerical | {"soromox"}), extra
