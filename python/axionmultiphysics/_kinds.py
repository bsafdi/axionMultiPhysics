"""The material kinds of the design grammar (docs/design_format.md, materials).

``soft_magnetic`` (a material with a nonlinear B-H law) is also accepted under its older name ``iron``: the two names
are one kind. Code that decides by a material's kind compares :func:`material_kind`, never the string a design wrote,
so that a design behaves the same under either name. Outputs that repeat a design's kind (the resolved design, the
scene's region roles) repeat the name the design was written with.
"""
from __future__ import annotations

from typing import Any

SOFT_MAGNETIC = "soft_magnetic"
MATERIAL_KINDS = ("vacuum", "linear", SOFT_MAGNETIC, "superconductor", "conductor")
_OLDER_NAMES = {"iron": SOFT_MAGNETIC}


def material_kind(name: Any) -> Any:
    """The kind a material's ``kind`` string names: ``"iron"`` gives ``"soft_magnetic"``; any other value is returned
    as it is."""
    return _OLDER_NAMES.get(name, name) if isinstance(name, str) else name


def is_soft_magnetic(name: Any) -> bool:
    """Whether ``name`` (a material kind, or a scene role) names the kind ``soft_magnetic``, by either name."""
    return material_kind(name) == SOFT_MAGNETIC
