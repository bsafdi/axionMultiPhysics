"""The ``.npz`` files of the shared transient header (``cpp/src/transient_control.hpp``) read back by NumPy.

The C++ unit test ``test_transient_control`` writes its fixtures with ``--write-npz DIR``: an archive of assorted
members (``members.npz``, written twice to ``members_again.npz``) and the archive of a small series table
(``series.npz``). Here they are opened with ``zipfile`` and ``numpy.load`` only (no other package, no pickles) and
compared bitwise with values built from the same definitions as in the C++ program. The binary is found through
``AXMP_TRANSIENT_CONTROL_TEST`` (its path), else next to the ``axmp`` executable (``AXMP_BIN``/``AXMP_EXE``), else in
the build directories ``build-mpi``, ``build``, ``build-seq`` of this checkout. Seconds.
"""
from __future__ import annotations

import os
import struct
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
NAME = "test_transient_control"


def _binary() -> Path | None:
    explicit = os.environ.get("AXMP_TRANSIENT_CONTROL_TEST")
    if explicit:
        return Path(explicit)
    dirs = [Path(os.environ[v]).parent for v in ("AXMP_BIN", "AXMP_EXE") if os.environ.get(v)]
    dirs += [ROOT / d for d in ("build-mpi", "build", "build-seq")]
    for d in dirs:
        if (d / NAME).is_file():
            return d / NAME
    return None


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory) -> Path:
    exe = _binary()
    if exe is None:
        pytest.skip(f"{NAME} was not found (AXMP_TRANSIENT_CONTROL_TEST, next to AXMP_BIN/AXMP_EXE, or a build directory)")
    out = tmp_path_factory.mktemp("transient_npz")
    run = subprocess.run([str(exe), "--write-npz", str(out)], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    return out


def _expected_members() -> dict[str, np.ndarray]:
    e = {
        "f8_ramp": np.arange(1000, dtype=np.float64) / 7.0,
        "f8_special": np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 5e-324, 1.7976931348623157e308,
                                -2.2250738585072014e-308, 1.0 / 3.0]),
        "i8_values": np.array([0, 1, -1, 2**63 - 1, -2**63, 1234567890123], dtype=np.int64),
        "matrix": np.array([[10.0 * r + c for c in range(4)] for r in range(3)]),
        "scalar": np.array(2.5),
        "empty": np.zeros(0),
        "big": 0.5 * np.arange(20000, dtype=np.float64),
        "circuits.supply.current_A": np.array([1.0, 2.0, 3.0]),
    }
    for k in range(70):
        e[f"m{k:03d}"] = np.array([float(k)])
    return e


def _same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def test_members_read_back_bitwise(fixtures):
    want = _expected_members()
    with np.load(fixtures / "members.npz", allow_pickle=False) as z:
        assert list(z.files) == list(want), "member names and order"
        for name, ref in want.items():
            got = z[name]
            assert got.dtype == np.dtype("<f8" if ref.dtype.kind == "f" else "<i8"), name
            assert _same_bits(got, ref.astype(got.dtype)), name
            assert not np.isfortran(got) or got.ndim < 2, name


def test_archive_is_a_stored_zip_with_valid_crcs(fixtures):
    for f in ("members.npz", "series.npz"):
        with zipfile.ZipFile(fixtures / f) as z:
            assert z.testzip() is None, f"CRC-32 of {f}"
            for info in z.infolist():
                assert info.compress_type == zipfile.ZIP_STORED, info.filename
                assert info.date_time == (1980, 1, 1, 0, 0, 0), info.filename
                assert info.extra == b"" and info.comment == b"", info.filename
                with z.open(info) as m:
                    head = m.read(10)
                    assert head[:8] == b"\x93NUMPY\x01\x00", info.filename
                    (hlen,) = struct.unpack("<H", head[8:10])
                    assert (10 + hlen) % 64 == 0, f"{info.filename}: data not aligned to 64 bytes"
                    header = m.read(hlen)
                    assert header.endswith(b"\n"), info.filename
                    m.seek(0)
                    version = np.lib.format.read_magic(m)
                    assert version == (1, 0), info.filename


def test_writer_is_deterministic(fixtures):
    assert (fixtures / "members.npz").read_bytes() == (fixtures / "members_again.npz").read_bytes()


def test_no_temporary_files_left(fixtures):
    """The writer renames a temporary file onto the archive: only the three archives remain."""
    assert sorted(p.name for p in fixtures.iterdir()) == ["members.npz", "members_again.npz", "series.npz"]


def test_series_archive(fixtures):
    i = np.arange(50)
    want = {
        "t_s": i / 8.0,
        "circuits.supply.current_A": i / 3.0,
        "regions.core.joule_J": (i * i) / 9.0,
    }
    with np.load(fixtures / "series.npz", allow_pickle=False) as z:
        assert list(z.files) == list(want)
        for name, ref in want.items():
            assert _same_bits(z[name], ref), name
