"""The B-H file reader ``axionmultiphysics.bh.read_curve`` (docs/design_format.md, materials): delimited text with a
header naming quantities and units (or ``columns=``), comments, decimal commas, unit conversion to the grammar's units,
the refusals, and the round trip into a design.

References: the unit definitions (1 Oe = 1000/(4 pi) A/m, 1 G = 1e-4 T, 1 kG = 0.1 T, 1 mT = 1e-3 T, 1 kA/m = 1000 A/m,
1 A/cm = 100 A/m, 1 emu/cm^3 = 1000 A/m), applied here once per value (relative 1e-15: one multiplication).

Pure Python except the round-trip test (compiled core).
"""
from __future__ import annotations

import json
import math

import pytest

try:
    from axionmultiphysics import bh
except ImportError as _e:  # before the reader exists every test fails on this, and the file still collects
    bh, _IMPORT_ERROR = None, _e


@pytest.fixture(autouse=True)
def _the_reader_exists():
    if bh is None:
        pytest.fail(f"axionmultiphysics.bh: {_IMPORT_ERROR}")

OE = 1000.0 / (4.0 * math.pi)
H = [0.0, 10.0, 100.0, 1000.0, 1e4]
B = [0.0, 0.1, 0.9, 1.5, 1.8]


def write(tmp_path, text, name="curve.txt", encoding="utf-8"):
    p = tmp_path / name
    p.write_bytes(text.encode(encoding))
    return p


def close(a, b, rel=1e-15):
    assert len(a) == len(b), (a, b)
    for x, y in zip(a, b):
        assert x == pytest.approx(y, rel=rel, abs=0.0), (a, b)


@pytest.mark.parametrize("header,h_factor,col,y_factor", [
    ("H [A/m], B [T]", 1.0, "B_T", 1.0),
    ("H (kA/m), B (mT)", 1000.0, "B_T", 1e-3),
    ("H Oe, B G", OE, "B_T", 1e-4),
    ("H [A/cm], B [kG]", 100.0, "B_T", 0.1),
    ("H_A_m, J_T", 1.0, "J_T", 1.0),
    ("H [Oe], J [mT]", OE, "J_T", 1e-3),
    ("H [A/m], M [kA/m]", 1.0, "M_A_m", 1000.0),
    ("H [A/m], M [emu/cm3]", 1.0, "M_A_m", 1000.0),
    ("H [A/m], M [emu/cm^3]", 1.0, "M_A_m", 1000.0),
    ("B [T], H [A/m]", None, "B_T", None),
])
def test_headers_name_the_columns_and_their_units(tmp_path, header, h_factor, col, y_factor):
    if h_factor is None:  # B first: the reader keeps the quantities, whatever the order
        rows = "\n".join(f"{b}, {h}" for h, b in zip(H, B))
        h_factor, y_factor = 1.0, 1.0
    else:
        rows = "\n".join(f"{h}, {b}" for h, b in zip(H, B))
    c = bh.read_curve(write(tmp_path, header + "\n" + rows + "\n"))
    assert c["law"] == "table" and set(c) == {"law", "H_A_m", col, "source"}, c
    close(c["H_A_m"], [h * h_factor for h in H])
    close(c[col], [b * y_factor for b in B])


@pytest.mark.parametrize("text", [
    "# a comment\n% a COMSOL comment\n// another\n; and another\nH [A/m]\tB [T]\n" + "\n".join(f"{h}\t{b}" for h, b in zip(H, B)),
    "H [A/m] B [T]\n\n" + "\n".join(f"  {h}    {b}  " for h, b in zip(H, B)) + "\n\n",
    "H [A/m];B [T]\n" + "\n".join(f"{h};{b}".replace(".", ",") for h, b in zip(H, B)),
    "﻿H [A/m],B [T]\r\n" + "\r\n".join(f"{h},{b}" for h, b in zip(H, B)),
], ids=["tab_and_comments", "spaces_and_blank_lines", "semicolon_decimal_comma", "bom_crlf"])
def test_delimiters_comments_and_decimal_commas(tmp_path, text):
    c = bh.read_curve(write(tmp_path, text))
    close(c["H_A_m"], H)
    close(c["B_T"], B)


def test_a_file_without_a_header_needs_columns(tmp_path):
    p = write(tmp_path, "\n".join(f"{b} {h}" for h, b in zip(H, B)))
    with pytest.raises(ValueError, match="columns="):
        bh.read_curve(p)
    c = bh.read_curve(p, columns=("B:G", "H:Oe"))
    close(c["H_A_m"], [h * OE for h in H])
    close(c["B_T"], [b * 1e-4 for b in B])
    c = bh.read_curve(p, columns=("B_T", "H_A_m"))
    close(c["H_A_m"], H)
    close(c["B_T"], B)


def test_columns_win_over_a_header(tmp_path):
    p = write(tmp_path, "H [A/m], B [T]\n" + "\n".join(f"{h}, {b}" for h, b in zip(H, B)))
    c = bh.read_curve(p, columns=("H:kA/m", "B:T"))
    close(c["H_A_m"], [h * 1000.0 for h in H])


@pytest.mark.parametrize("text,word", [
    ("H [furlong/s], B [T]\n1, 1\n2, 2\n", "A/m"),
    ("H, B\n1, 1\n2, 2\n", "unit"),
    ("H [A/m], B [T], X [T]\n1, 1, 1\n2, 2, 2\n", "line"),
    ("H [A/m], B [T]\n1, 1\n2, abc\n", "line 3"),
    ("H [A/m], H [A/m]\n1, 1\n2, 2\n", "B"),
    ("H [A/m], M [G]\n1, 1\n2, 2\n", "emu"),
], ids=["unknown_unit", "no_unit", "three_columns", "not_a_number", "no_second_quantity", "gauss_for_M"])
def test_refusals_name_the_line_or_the_accepted_units(tmp_path, text, word):
    with pytest.raises(ValueError) as e:
        bh.read_curve(write(tmp_path, text))
    assert word in str(e.value), str(e.value)


def test_the_source_says_where_the_rows_came_from_and_what_was_converted(tmp_path):
    p = write(tmp_path, "H [Oe], B [G]\n" + "\n".join(f"{h}, {b}" for h, b in zip(H, B)), name="sheet_17.csv")
    c = bh.read_curve(p, source="Example handbook, Fig. 3")
    s = c["source"]
    assert s.startswith("Example handbook, Fig. 3; read from sheet_17.csv"), s
    assert "converted from Oe to A/m" in s and "converted from G to T" in s, s
    assert "converted" not in bh.read_curve(write(tmp_path, "H [A/m], B [T]\n1, 0.1\n2, 0.2\n"))["source"]


def test_a_read_curve_is_a_valid_bh_object(tmp_path):
    """The reader's output is the bh of an iron material as it stands: validate accepts it and resolve's data end is
    the last row's B."""
    import axionmultiphysics as axmp
    from axionmultiphysics import _core

    Js, mur = 2.0, 1e4
    Ms, a = Js / 1.25663706212e-6, Js / 1.25663706212e-6 / (mur - 1)
    Hs = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1e3, 1e4, 1e5]
    Bs = [1.25663706212e-6 * (h + Ms * h / (a + h)) for h in Hs]
    p = write(tmp_path, "H (Oe)\tB (G)\n" + "\n".join(f"{h / OE!r}\t{b / 1e-4!r}" for h, b in zip(Hs, Bs)))
    curve = bh.read_curve(p)
    doc = {"schema": "axionmultiphysics.design/1", "name": "read", "materials": {"steel": {"kind": "iron", "bh": curve}},
           "regions": [{"name": "core", "shape": {"rect": {"r": [0, 0.1], "z": [-0.05, 0.05]}}, "material": "steel"}]}
    assert axmp.Design(doc).validate()["ok"] is True
    s = json.loads(_core.resolve(json.dumps(doc)))["materials"]["steel"]["bh"]
    assert s["B_data_max_T"] == pytest.approx(Bs[-1], rel=1e-12) and s["H_data_max_A_m"] == pytest.approx(1e5, rel=1e-12)
