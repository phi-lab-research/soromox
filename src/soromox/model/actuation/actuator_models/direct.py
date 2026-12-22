"""Immediate conversion of command to effort."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DirectEffort:
    """Pass one command in the transmission's effort unit without memory."""
