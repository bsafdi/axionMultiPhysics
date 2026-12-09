"""Magnetic B-H laws of soft-magnetic materials: read a measured curve from a delimited text file, and report a
material's law.

:func:`read_curve` reads a two-column B-H file (CSV, semicolon- or tab-separated, or columns separated by spaces;
comments starting with ``#``, ``%``, ``//`` or ``;``) whose header names the quantities and their units, converts the
values to the design grammar's units and returns the object ``bh`` of a ``soft_magnetic`` material (``{"law":
"table", "H_A_m": [...], "B_T" | "J_T" | "M_A_m": [...], "source": ...}``). It is pure Python; the design parser checks
the rows (order, monotonicity, the magnetization's fall below vacuum) when the table is used.

:func:`material_report` is the law report of a material (``axmp material``): the law, its initial permeability and
saturation polarization, a fixed sample, its checks, the design's findings at the material and the stated assumptions.
It needs the compiled core. See docs/design_format.md.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

__all__ = ["read_curve", "material_report"]

# The units of each quantity and the factor that converts a value to the grammar's unit (one multiplication).
_OE = 1000.0 / (4.0 * math.pi)  # A/m per oersted (1 Oe = 1000/(4 pi) A/m)
_UNITS = {
    "H": {"A/m": 1.0, "kA/m": 1000.0, "A/cm": 100.0, "Oe": _OE},
    "B": {"T": 1.0, "mT": 1e-3, "G": 1e-4, "kG": 0.1},
    "J": {"T": 1.0, "mT": 1e-3, "G": 1e-4, "kG": 0.1},
    "M": {"A/m": 1.0, "kA/m": 1000.0, "emu/cm3": 1000.0, "emu/cm^3": 1000.0, "emu/cc": 1000.0},
}
_ACCEPTED = {"H": "A/m, kA/m, A/cm or Oe", "B": "T, mT, G or kG", "J": "T, mT, G or kG",
             "M": "A/m, kA/m or emu/cm3 (also written emu/cm^3 or emu/cc)"}
_KEY = {"H": "H_A_m", "B": "B_T", "J": "J_T", "M": "M_A_m"}
_GRAMMAR_UNIT = {"H": "A/m", "B": "T", "J": "T", "M": "A/m"}
_GRAMMAR_NAMES = {"H_A_m": ("H", "A/m"), "B_T": ("B", "T"), "J_T": ("J", "T"), "M_A_m": ("M", "A/m")}
_COMMENT = ("#", "%", "//", ";")
_NUMBER = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")
_FORMS = (re.compile(r"^(\w+?)\s*\[\s*(.*?)\s*\]$"), re.compile(r"^(\w+?)\s*\(\s*(.*?)\s*\)$"),
          re.compile(r"^([A-Za-z]+)\s+(\S.*)$"), re.compile(r"^([A-Za-z]+)_(.+)$"))


def _unit(q: str, u: str) -> str | None:
    """The unit as listed for quantity q (the "_" spelling of a grammar name, A_m, read as A/m), or None."""
    units = _UNITS[q]
    if u in units:
        return u
    v = u.replace("_", "/")
    return v if v in units else None


def _column(field: str, where: str) -> tuple[str, str]:
    """(quantity, unit) of a header field or a ``columns=`` entry: ``Q [u]``, ``Q (u)``, ``Q u``, ``Q_u``, ``Q:u`` or a
    grammar name (``H_A_m``, ``B_T``, ``J_T``, ``M_A_m``)."""
    f = field.strip()
    if f in _GRAMMAR_NAMES:
        return _GRAMMAR_NAMES[f]
    q, u = f, None
    if ":" in f:
        q, u = (x.strip() for x in f.split(":", 1))
    else:
        for form in _FORMS:
            m = form.match(f)
            if m:
                q, u = m.group(1), m.group(2)
                break
    if q not in _UNITS:
        raise ValueError(f"{where}: the column {field.strip()!r} is not a quantity of a B-H file: name it H (A/m, kA/m, "
                         "A/cm, Oe), B or J (T, mT, G, kG) or M (A/m, kA/m, emu/cm3), with its unit")
    if not u:
        raise ValueError(f"{where}: the column {field.strip()!r} names no unit; {q} takes {_ACCEPTED[q]} "
                         f"(write e.g. '{q} [{_GRAMMAR_UNIT[q]}]')")
    unit = _unit(q, u)
    if unit is None:
        raise ValueError(f"{where}: the unit {u!r} of the column {field.strip()!r} is not one of the units of {q}: "
                         f"{_ACCEPTED[q]}")
    return q, unit


def _split(line: str, delim: str | None) -> list[str]:
    return [x.strip() for x in line.split(delim)] if delim else line.split()


def _is_number(field: str, decimal_comma: bool) -> bool:
    return bool(_NUMBER.match(field.replace(",", ".") if decimal_comma else field))


def _header_fields(tokens: list[str], delim: str | None) -> list[str]:
    """The header's fields; with a whitespace delimiter a quantity token takes the next token as its unit unless that
    token is itself a quantity (``H [A/m] B [T]``, ``H Oe B G``)."""
    if delim is not None:
        return tokens
    out: list[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t in _UNITS and i + 1 < len(tokens) and tokens[i + 1] not in _UNITS:
            out.append(t + " " + tokens[i + 1])
            i += 2
        else:
            out.append(t)
            i += 1
    return out


def read_curve(path: str | Path, *, columns: Any = None, source: str | None = None) -> dict:
    """Read a B-H curve from a delimited text file as the object ``bh`` of a ``soft_magnetic`` material.

    The file is UTF-8 (a leading byte-order mark is dropped) with one row per line; blank lines and lines starting
    (after spaces) with ``#``, ``%``, ``//`` or ``;`` are skipped. The first remaining line decides the delimiter: ``;``
    if it contains one (a ``,`` inside a field is then a decimal comma), else ``,``, else a tab, else runs of spaces.
    If that line's fields are not all numbers it is the header, which names exactly two columns, each a quantity and a
    unit: ``H [A/m]``, ``H (kA/m)``, ``H Oe``, ``H_Oe`` or the grammar names ``H_A_m``, ``B_T``, ``J_T``, ``M_A_m``.
    Quantities: H (A/m, kA/m, A/cm, Oe), B and J (T, mT, G, kG), M (A/m, kA/m, emu/cm3, emu/cm^3, emu/cc); exactly one
    H column and one of B, J or M, in either order.

    Args:
        path: the file.
        columns: two strings naming the file's columns in file order, each ``"<Q>:<unit>"`` or a grammar name, e.g.
            ``("H:Oe", "B:G")`` or ``("B_T", "H_A_m")``. Required for a file without a header (H-B and B-H orders both
            occur); given with a header, it wins.
        source: where the data come from (a publication, a figure); the returned source starts with it.

    Returns:
        ``{"law": "table", "H_A_m": [...], "B_T" | "J_T" | "M_A_m": [...], "source": text}``, the rows in file order,
        each value converted once (``value * factor``; 1 Oe = 1000/(4 pi) A/m, 1 G = 1e-4 T, 1 emu/cm3 = 1000 A/m).
        The source says which file the rows came from and which units were converted.

    Raises:
        ValueError: a header that does not name two columns with known quantities and units, a file without a header
            and without ``columns``, a row that is not two numbers (with the line number), a file without rows.
    """
    p = Path(path)
    text = p.read_bytes().decode("utf-8")
    if text.startswith("﻿"):
        text = text[1:]
    lines = []  # (physical line number from 1, text)
    for k, raw in enumerate(text.split("\n"), start=1):
        line = raw[:-1] if raw.endswith("\r") else raw
        s = line.strip()
        if not s or s.startswith(_COMMENT):
            continue
        lines.append((k, line))
    if not lines:
        raise ValueError(f"{p.name}: the file has no rows (every line is blank or a comment)")
    first = lines[0][1]
    delim = ";" if ";" in first else ("," if "," in first else ("\t" if "\t" in first else None))
    comma = delim == ";"
    header = None
    if not all(_is_number(f, comma) for f in _split(first, delim)):
        header = lines[0]
        lines = lines[1:]
    if columns is not None:
        if isinstance(columns, str) or len(columns) != 2:
            raise ValueError(f"columns must name the file's two columns in file order, e.g. ('H:Oe', 'B:G'); got {columns!r}")
        cols = [_column(str(c), "columns") for c in columns]
    elif header is not None:
        n, line = header
        fields = _header_fields(_split(line, delim), delim)
        if len(fields) != 2:
            raise ValueError(f"line {n}: the header names {len(fields)} columns; a B-H file has two")
        cols = [_column(f, f"line {n}") for f in fields]
    else:
        raise ValueError("a file without a header naming its columns is ambiguous (H-B and B-H orders both occur): pass "
                         "columns=(...), e.g. columns=('H:A/m', 'B:T')")
    where = "columns" if columns is not None else f"line {header[0]}"
    qs = [q for q, _ in cols]
    if qs.count("H") != 1 or len(set(qs)) != 2:
        raise ValueError(f"{where}: the columns are {qs[0]} and {qs[1]}; a B-H file has one H column and one of B, J or M")
    if not lines:
        raise ValueError(f"{p.name}: the file has a header but no rows")
    values: list[list[float]] = [[], []]
    for n, line in lines:
        fields = _split(line, delim)
        if len(fields) != 2 or not all(_is_number(f, comma) for f in fields):
            raise ValueError(f"line {n}: expected two numbers, found {line.strip()!r}")
        for j, f in enumerate(fields):
            values[j].append(float(f.replace(",", ".") if comma else f))
    out: dict[str, Any] = {"law": "table"}
    notes = []
    order = sorted(range(2), key=lambda j: cols[j][0] != "H")  # the H column first
    for j in order:
        q, unit = cols[j]
        factor = _UNITS[q][unit]
        out[_KEY[q]] = [v * factor for v in values[j]]
        if unit != _GRAMMAR_UNIT[q]:
            notes.append(f"converted from {unit} to {_GRAMMAR_UNIT[q]}")
    text_source = f"read from {p.name}" + "".join("; " + x for x in notes)
    out["source"] = (source + "; " if source else "") + text_source
    return out


def material_report(design: Any, name: str, B_T: Any = None) -> dict:
    """The law report of the material ``name`` of a design (the object ``axmp material design.json NAME --json``
    prints; ``Design.material_report``).

    Args:
        design: a :class:`~axionmultiphysics.Design`, a design document (dict) or the path of a design file.
        name: a material of kind ``soft_magnetic`` (older name ``iron``) of the design (a built-in one included:
            ``iron``, ``iron_knee``).
        B_T: |B| values (T, finite, >= 0) at which the law is also evaluated (key ``evaluated``: H, dH/dB, the energy
            density and whether each point is beyond the law's data).

    Raises ImportError without the compiled core, AxionMultiPhysicsError for a design the parser refuses, an unknown
    material, or one not of kind ``soft_magnetic`` (``law.not_applicable``), and ValueError for a bad ``B_T``.
    """
    from .design import Design, load  # needs the compiled core

    if isinstance(design, Design):
        d = design
    elif isinstance(design, dict):
        d = Design(design)
    else:
        d = load(design)
    return d.material_report(name, B_T=B_T)


def _at_values(B_T: Any) -> list[float]:
    """``B_T`` as a list of floats, each finite and >= 0 (ValueError otherwise); None: no values."""
    if B_T is None:
        return []
    vals = [B_T] if isinstance(B_T, (int, float)) else list(B_T)
    out = []
    for v in vals:
        x = float(v)
        if not (math.isfinite(x) and x >= 0.0):
            raise ValueError(f"B_T must be finite numbers >= 0 (T): the laws are odd, H(-B) = -H(B); got {v!r}")
        out.append(x)
    return out
