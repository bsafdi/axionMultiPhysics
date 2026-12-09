"""Both static engines evaluate their magnetic laws through the shared pointwise kernels (cpp/src/magnetic_kernels.hpp).

The kernels are checked point by point and against a manufactured solution in C++ (cpp/tests/test_magnetic_kernels.cpp,
cpp/tests/test_magnetic_kernels_mms.cpp); the engines' results are checked bit for bit against main by G0 and the
before/after harness. Neither tells whether an engine calls the kernels at all: an engine that kept its
own expressions would pass both while the background branch, which later changes add to the kernels only, never
reached it. This file reads the engine sources:

- the 3D engine (model3d.cpp): the residual coefficient calls ``flux_3d``, the tangent and secant coefficient
  ``tangent_3d``, the energy (modes 1 and 2) ``energy_density_3d`` and ``secant_nu_3d``; none of them calls a law
  directly. The residual and tangent pass MFEM's ``Norml2``, energy mode 1 passes ``std::sqrt`` of ``c * c`` (each call
  site keeps its own expression of |B|);
- the axisymmetric engine (axi_poloidal.cpp): ``PoloidalProblem::assemble_at`` (its volume part, before the thin
  layers) calls ``point_2d``, ``residual_2d`` and ``tangent_2d`` and no law directly;
- the header is internal (cpp/src, not installed), includes no MFEM header (the axisymmetric engine and the tests use
  it without MFEM types), and carries no milestone identifier.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "cpp" / "src"
HEADER = SRC / "magnetic_kernels.hpp"
DIRECT = re.compile(r"(->|\.)\s*(nu|dnu_dB2|energy|H|dHdB)\s*\(")


def _block(text: str, start: str, end: str | None = None) -> str:
    """From the first line containing ``start`` to the matching closing brace of the first ``{`` after it (or to ``end``)."""
    i = text.find(start)
    assert i >= 0, f"{start!r} not found"
    if end is not None:
        j = text.find(end, i)
        assert j >= 0, f"{end!r} not found after {start!r}"
        return text[i:j]
    k = text.find("{", i)
    depth = 0
    for j in range(k, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j + 1]
    raise AssertionError(f"unbalanced braces after {start!r}")


def _code(text: str) -> str:
    """The text without // comments."""
    return "\n".join(line.split("//", 1)[0] for line in text.splitlines())


def test_the_header_is_internal_and_engine_neutral():
    assert HEADER.is_file(), "cpp/src/magnetic_kernels.hpp"
    assert not (ROOT / "cpp" / "include" / "axionmultiphysics" / "magnetic_kernels.hpp").exists(), "the header is internal"
    text = HEADER.read_text("utf-8")
    assert not re.search(r'#include\s*[<"]mfem', text), "the kernels use no MFEM type"
    for name in ("flux_3d", "tangent_3d", "secant_nu_3d", "energy_density_3d", "point_2d", "proj_2d", "residual_2d",
                 "tangent_2d", "kNuVac", "norm3", "dot3", "Point2D"):
        assert re.search(rf"\b{name}\b", text), f"magnetic_kernels.hpp declares {name}"
    for f in (HEADER, ROOT / "cpp" / "tests" / "test_magnetic_kernels.cpp", ROOT / "cpp" / "tests" / "test_magnetic_kernels_mms.cpp"):
        assert not re.search(r"\bNB\d", f.read_text("utf-8")), f"{f.name}: code comments carry no milestone identifier"


def test_the_3d_engine_calls_the_kernels():
    text = (SRC / "model3d.cpp").read_text("utf-8")
    assert re.search(r'#include\s*"magnetic_kernels\.hpp"', text), "model3d.cpp includes magnetic_kernels.hpp"
    res = _code(_block(text, "class NuBCoefficient"))
    assert "flux_3d(" in res, "the residual coefficient calls flux_3d"
    assert not DIRECT.search(res), f"the residual coefficient calls no law directly: {DIRECT.search(res).group(0)}"
    assert "Norml2()" in res and "std::sqrt" not in res, "the residual passes MFEM's Norml2"
    tan = _code(_block(text, "class NuTensorCoefficient"))
    assert "tangent_3d(" in tan, "the tangent coefficient calls tangent_3d"
    assert not DIRECT.search(tan), "the tangent coefficient calls no law directly"
    assert "Norml2()" in tan and "std::sqrt" not in tan, "the tangent passes MFEM's Norml2"
    en = _code(_block(text, "auto energy = [&]", "return allsum(W);"))
    assert "energy_density_3d(" in en, "energy mode 1 calls energy_density_3d"
    assert "secant_nu_3d(" in en, "energy mode 2 calls secant_nu_3d"
    assert not re.search(r"law\s*->\s*(nu|energy|dnu_dB2)\s*\(", en), "the energy calls no law directly"
    assert re.search(r"energy_density_3d\([^;]*std::sqrt\(", en), \
        "energy mode 1 passes std::sqrt(c * c) as |B| (its own expression, model3d.cpp energy mode 1)"
    assert re.search(r"secant_nu_3d\([^;]*Norml2\(\)", en), "energy mode 2 passes MFEM's Norml2 of the static field"


def test_the_axisymmetric_engine_calls_the_kernels():
    text = (SRC / "axi_poloidal.cpp").read_text("utf-8")
    assert re.search(r'#include\s*"magnetic_kernels\.hpp"', text), "axi_poloidal.cpp includes magnetic_kernels.hpp"
    body = _code(_block(text, "void PoloidalProblem::assemble_at", "// thin layers"))
    for name in ("point_2d(", "residual_2d(", "tangent_2d("):
        assert name in body, f"assemble_at calls {name[:-1]}"
    assert not re.search(r"bh\s*->\s*(nu|energy|dnu_dB2|H|dHdB)\s*\(", body), "assemble_at calls no law directly"
