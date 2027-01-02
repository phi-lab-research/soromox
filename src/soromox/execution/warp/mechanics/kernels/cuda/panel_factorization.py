"""Cooperative CUDA panel factorization for dense and independent systems."""

from pathlib import Path

from .....status import StatusCode

PANEL_FACTORIZATION_SOURCE = (
    f"constexpr int invalid_input = {int(StatusCode.INVALID_INPUT)};\n"
    f"constexpr int singular = {int(StatusCode.SINGULAR)};\n"
    + Path(__file__).with_suffix(".cuh").read_text(encoding="utf-8")
)
