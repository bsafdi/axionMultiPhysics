"""The interpolation of reversible permeability data in the frequency, in the full wave (docs/design_format.md, "Full
wave" under "Tabulated B-H law"): PCHIP in ln f of the real and of the imaginary part (monotone between neighbouring
rows: it keeps the sign of Im mu and does not overshoot), linear in |B|; its derivative in the frequency is continuous
within the rows, so dZ/domega is reported on a row too; lossless data whose real part changes sign between rows are
refused at parse; an adaptive band is split at the interior rows of dispersive data.

References: the ring core along its toroidal bias (exact for a toroidal winding), with the data interpolated by
scipy's PchipInterpolator (an independent implementation) or with the Debye law the rows sample; centred differences of
solved Z; the adaptive sweep of a band across a data row against direct solves.
"""
from __future__ import annotations

import copy
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

import axionmultiphysics as axmp

import _fullwave_permeability_cases as C

ref = C.ref
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import fullwave_indicator as FWI  # noqa: E402  (the TEM line's designs)

needs_3d = pytest.mark.skipif(not axmp.build_info()["engine_3d"], reason="needs the 3D engine (MPI build)")
slow = pytest.mark.skipif(not os.environ.get("AXMP_SLOW"), reason="3D full-wave solves; set AXMP_SLOW=1")

# The ring core against its closed form: the full wave's own (k l)^2 correction, below 2e-4 at these frequencies and
# permeabilities (tests/test_fullwave_permeability_axi.py, TOL_RING_CORE).
TOL_RING_CORE = 2e-4
NI = C.ring_core_NI(300.0)
(R1, R2), HEIGHT = C.RING_CORE["r"], C.RING_CORE["z"][1] - C.RING_CORE["z"][0]
SWEPT = [4.5e4, 1.6e5, 4.4e5]          # between the rows of both row sets below


def _mu(f):
    """The Debye relaxation the rows sample (the ring-core data of the axisymmetric tests)."""
    return complex(ref.debye(f, 60.0 + 0.0j, 20.0, 1.0e5))


def _rows(per_decade):
    return list(10 ** np.round(np.arange(4.0, 6.0 + 1e-9, 1.0 / per_decade), 9))


def _ring(rows, fn=_mu, freqs=SWEPT):
    return C.ring_core(C.obj(lambda f, B=0.0: fn(f), 900.0, f_rows=rows), NI, freqs=freqs)


@pytest.fixture(scope="module")
def vacuum(tmp_path_factory):
    return axmp.Design(C.ring_core(C.VACUUM, NI, freqs=SWEPT)).solve(tmp_path_factory.mktemp("vac"), verbose=0)


def _dZ(res, vac):
    return np.array([C.Z(a) - C.Z(b) for a, b in zip(C.rows(res), C.rows(vac))])


def _closed(fn):
    return np.array([ref.ring_core_dZ(f, HEIGHT, R1, R2, lambda r, f=f: fn(f)) for f in SWEPT])


# The data's error between rows against the law they sample: over a Debye relaxation's whole range PCHIP in ln f is
# within 1.3e-3 at 10 rows per decade and 2.0e-2 at 3 (linear in f 9.6e-3 and 1.1e-1; docs/design_format.md). At the
# swept frequencies here, measured: dZ against the Debye law 1.4e-4 (10 rows per decade) and 8.8e-3 (3), and the closed
# form with the linear interpolant 4.8e-3 and 6.0e-2. The tolerances lie between the measured values and the bounds
# over the range; the linear interpolant misses them by more than 3x (premise).
TOL_DEBYE = {10: 1e-3, 3: 1.5e-2}


@pytest.mark.parametrize("per_decade", [10, 3])
def test_between_rows_the_data_are_their_pchip_in_ln_f(tmp_path, vacuum, per_decade):
    """Ring core along its toroidal bias, swept between the rows: dZ equals the closed form with scipy's PCHIP of the
    rows in ln f (the stated interpolant, to the full wave's own correction), and the Debye law the rows sample to the
    interpolant's accuracy. Plants: the nearest row; linear in f; one row everywhere."""
    rows = _rows(per_decade)
    res = axmp.Design(_ring(rows)).solve(tmp_path / "obj", verbose=0)
    dz = _dZ(res, vacuum)
    pchip = _closed(lambda f: complex(ref.pchip_log_f(rows, [_mu(x) for x in rows], f)))
    debye = _closed(_mu)
    linear = _closed(lambda f: complex(np.interp(f, rows, [_mu(x).real for x in rows]) +
                                       1j * np.interp(f, rows, [_mu(x).imag for x in rows])))
    e_pchip, e_debye, e_linear = C.max_rel(dz, pchip), C.max_rel(dz, debye), C.max_rel(linear, debye)
    print(f"\n{per_decade} rows per decade: against PCHIP {e_pchip:.2e}, against the Debye law {e_debye:.2e}; "
          f"linear in f against the Debye law {e_linear:.2e}")
    assert e_pchip < TOL_RING_CORE, (dz, pchip)
    assert e_debye < TOL_DEBYE[per_decade], (dz, debye)
    assert e_linear > 3 * TOL_DEBYE[per_decade], e_linear     # premise: the interpolant is resolved
    for row in C.rows(res):
        assert row["power_balance_rel"] < 1e-8, row


def test_pchip_keeps_the_sign_of_the_loss(tmp_path, vacuum):
    """Passive data with Im mu = 0 on some rows: PCHIP is flat between two lossless rows (no loss at all there) and
    stays positive between lossy ones, where a spline would undershoot below zero. The ring core's magnetic loss
    (bulk_losses) is exactly zero at 4.5e4 Hz (between the lossless rows 3e4 and 6e4) and positive at 1.6e5 Hz; dZ
    equals the PCHIP closed form."""
    rows = [1.0e4, 3.0e4, 6.0e4, 1.0e5, 2.0e5, 4.0e5, 1.0e6]
    im = [0.0, 0.0, 0.0, 15.0, 1.0, 0.0, 0.0]
    data = dict(zip(rows, [complex(40.0 - 5 * k, v) for k, v in enumerate(im)]))
    res = axmp.Design(_ring(rows, fn=lambda f: data[f])).solve(tmp_path / "obj", verbose=0)
    dz = _dZ(res, vacuum)
    pchip = _closed(lambda f: complex(ref.pchip_log_f(rows, [data[x] for x in rows], f)))
    assert C.max_rel(dz, pchip) < TOL_RING_CORE, (dz, pchip)
    r = C.rows(res)
    assert r[0]["bulk_losses"]["fe"]["R_ohm"] == 0.0, r[0]["bulk_losses"]
    assert r[1]["bulk_losses"]["fe"]["R_ohm"] > 0.0 and r[2]["bulk_losses"]["fe"]["R_ohm"] >= 0.0, r[1]["bulk_losses"]
    for row in r:
        assert row["power_balance_rel"] < 1e-8, row


def test_lossless_data_that_change_sign_are_refused():
    """A lossless real part that changes sign between rows passes through mu = 0, where the operator is singular:
    refused at parse (law.table_invalid at .../re, naming the entries); with a loss there it is accepted."""
    rows = [1.0e6, 2.0e6]
    doc = C.ring_core(C.obj(lambda f, B=0.0: 5.0 if f < 1.5e6 else -5.0, 900.0, f_rows=rows), NI, freqs=[1.5e6])
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        axmp.Design(copy.deepcopy(doc)).validate()
    assert e.value.code == "law.table_invalid" and e.value.where.endswith("/re"), (e.value.code, e.value.where)
    assert "mu = 0" in str(e.value) and e.value.details.get("rows"), (str(e.value), e.value.details)
    lossy = C.ring_core(C.obj(lambda f, B=0.0: 5.0 + 0.5j if f < 1.5e6 else -5.0 + 0.5j, 900.0, f_rows=rows), NI,
                        freqs=[1.5e6])
    axmp.Design(lossy).validate()


# dZ_domega_H against centred differences at f (1 +- 1e-3) on a data row, where the PCHIP interpolant's second
# derivative jumps, so the differences carry an error of order 1e-3 times that jump's share: measured 5.5e-5 (between
# rows the 3D derivative test measured 2.3e-8). 10x.
TOL_DZDW_ON_ROW = 5e-4


@needs_3d
def test_3d_frequency_derivative_is_reported_on_a_data_row(tmp_path):
    """PCHIP is continuously differentiable: dZ_domega_H (with the d nu/d omega term) is reported on a frequency row of
    dispersive data and equals centred differences of the solved Z (the TEM line, rf_only, one rank)."""
    mu = {1.0e7: 6.0, 1.0e8: 5.0, 1.0e9: 3.0}
    data = C.obj(lambda f, B=0.0: mu[f], lambda f, B=0.0: mu[f], f_rows=sorted(mu))
    freqs = [1.0e8 * (1 - 1e-3), 1.0e8, 1.0e8 * (1 + 1e-3)]
    doc, _ = FWI.tem_design(tmp_path, "pec", 1, 0, freqs)
    doc["materials"]["fe"] = data
    doc["regions"][0]["material"] = "fe"
    r = axmp.Design(doc).solve(tmp_path / "run", verbose=0).data
    rows = r["fullwave"]["sweep"]
    z = [C.Z(x) for x in rows]
    w = [2 * math.pi * x["f_Hz"] for x in rows]
    fd = (z[2] - z[0]) / (w[2] - w[0])
    mid = rows[1]
    assert "dZ_domega_withheld" not in mid and "d nu/dw" in mid["dZ_domega_scope"], mid.get("dZ_domega_withheld")
    d = mid["dZ_domega_H"]
    dz = complex(d["re"][0][0], d["im"][0][0])
    print(f"\ndZ/domega on a data row against centred differences: {C.rel(dz, fd):.2e}")
    assert C.rel(dz, fd) < TOL_DZDW_ON_ROW, (dz, fd)
    assert r["fullwave"]["small_signal"]["fe"]["dispersive"] is True


# ---------------------------------------------------------------- the adaptive sweep across a data row (3D)
@needs_3d
@slow
def test_3d_adaptive_band_is_split_at_the_rows_of_dispersive_data(tmp_path):
    """The biased core with isotropic Debye data (30 to 4, 1e7 Hz) on rows at 3, 10 and 30 MHz, an adaptive band of 5 to
    20 MHz across the 10 MHz row: the band is split at the row, each interval converges with no pole of its model in it
    (the device has no resonance in the band), there is no self-resonance and no non-passive pole, and the merged
    dense curve matches direct solves to the tolerance. Without the split the rational model answered the row with a
    cluster of poles next to it, three of them listed as resonances (measured)."""
    ranks = int(os.environ.get("AXMP_TEST_RANKS", "1"))
    rows = [3.0e6, 1.0e7, 3.0e7]
    mu = lambda f, B=0.0: complex(ref.debye(f, 30.0, 4.0, 1.0e7))  # noqa: E731
    doc = C.biased_core(C.obj(mu, mu, f_rows=rows), three_d=True)
    doc["fullwave"] = {"boundary": "pec", "adaptive": {"f_min_Hz": 5.0e6, "f_max_Hz": 2.0e7, "tolerance": 1e-3}}
    r = axmp.Design(copy.deepcopy(doc)).solve(tmp_path / "adaptive", verbose=0, mpi_ranks=ranks).data
    ad = r["fullwave"]["adaptive"]
    assert ad["split_at_rows_Hz"] == [1.0e7], ad.get("split_at_rows_Hz")
    assert [x["interval_Hz"] for x in ad["intervals"]] == [[5.0e6, 1.0e7], [1.0e7, 2.0e7]]
    assert ad["converged"] is True, ad["stop_reason"]
    assert r["fullwave"]["self_resonances"] == [], r["fullwave"]["self_resonances"]
    classes = [p["class"] for p in ad["poles"]]
    assert "non_passive" not in classes and "resonance" not in classes, ad["poles"]
    assert np.all(np.diff(ad["dense"]["f_Hz"]) > 0)    # the intervals' dense curves joined once at the row
    # the models (one per interval) against direct solves between the solved frequencies, at the tolerance
    from axionmultiphysics.circuit import fullwave_model
    probe = [6.3e6, 9.2e6, 1.12e7, 1.7e7]
    d = copy.deepcopy(doc)
    d["fullwave"] = {"boundary": "pec", "frequencies": probe}
    direct = axmp.Design(d).solve(tmp_path / "direct", verbose=0, mpi_ranks=ranks).data["fullwave"]["sweep"]
    model = fullwave_model(r)
    for row in direct:
        zm = complex(model(row["f_Hz"])["Z_matrix"][0, 0])
        print(f"\nadaptive model at {row['f_Hz']:.3e} Hz against a direct solve: {C.rel(zm, C.Z(row)):.2e}")
        assert C.rel(zm, C.Z(row)) < 1e-3, (row["f_Hz"], zm, C.Z(row))


# The impedance plates of the TEM line between two plates (benchmarks/fw3d_robin_validation.py: an imported mesh, rf_only,
# one rank, seconds per solve), shorted at the far end: no resonance below c / (4 l) = 250 MHz. Their wall material is
# an object law with isotropic Debye data (30 to 4, 3e7 Hz) on rows at 10, 30 and 100 MHz, and a conductivity low
# enough for the wall to carry a large part of Re Z (with copper's the wall's share is too small to disturb a model).
ROBIN_ROWS = [1.0e7, 3.0e7, 1.0e8]
SIGMA_WALL = 1.0e4
ROBIN_BAND = [1.5e7, 6.0e7]
ROBIN_PROBES = [1.8e7, 2.6e7, 3.5e7, 5.0e7]


def _impedance_line(wd, rows=ROBIN_ROWS):
    import fw3d_robin_validation as robin
    mu = lambda f, B=0.0: complex(ref.debye(f, 30.0, 4.0, 3.0e7))  # noqa: E731
    doc, _ = robin.build(wd, termination="pec", plates="impedance", nx=6, order=1)
    doc["materials"]["copper_ibc"] = C.obj(mu, mu, f_rows=rows, sigma_S_m=SIGMA_WALL)
    doc["fullwave"].pop("frequencies", None)
    return doc


def _adaptive_across_the_row(doc, wd):
    """The adaptive sweep of ROBIN_BAND (one rank), and its merged model against direct solves at ROBIN_PROBES."""
    doc = copy.deepcopy(doc)
    doc["fullwave"]["adaptive"] = {"f_min_Hz": ROBIN_BAND[0], "f_max_Hz": ROBIN_BAND[1], "tolerance": 1e-3}
    r = axmp.Design(copy.deepcopy(doc)).solve(wd / "adaptive", verbose=0).data
    fw = r["fullwave"]
    ad = fw["adaptive"]
    print(f"\nsplit {ad.get('split_at_rows_Hz')}, solves {len(fw['sweep'])}, converged {ad['converged']}, "
          f"poles {[(p['class'], p.get('f_Hz')) for p in ad['poles']]}")
    from axionmultiphysics.circuit import fullwave_model
    d = copy.deepcopy(doc)
    d["fullwave"].pop("adaptive")
    d["fullwave"]["frequencies"] = ROBIN_PROBES
    direct = axmp.Design(d).solve(wd / "direct", verbose=0).data["fullwave"]["sweep"]
    model = fullwave_model(r)
    errors = []
    for row in direct:
        zm = complex(model(row["f_Hz"])["Z_matrix"][0, 0])
        errors.append(C.rel(zm, C.Z(row)))
        print(f"adaptive model at {row['f_Hz']:.3e} Hz against a direct solve: {errors[-1]:.2e}")
    return fw, ad, errors


def _assert_split_at_the_row(fw, ad, errors):
    assert ad["split_at_rows_Hz"] == [3.0e7], ad.get("split_at_rows_Hz")
    assert [x["interval_Hz"] for x in ad["intervals"]] == [[1.5e7, 3.0e7], [3.0e7, 6.0e7]]
    assert ad["converged"] is True, ad["stop_reason"]
    assert fw["self_resonances"] == [], fw["self_resonances"]
    classes = [p["class"] for p in ad["poles"]]
    assert "non_passive" not in classes and "resonance" not in classes, ad["poles"]
    assert not [p for p in ad["poles"] if ROBIN_BAND[0] <= p["f_Hz"] <= ROBIN_BAND[1]], ad["poles"]
    assert max(errors) < 1e-3, errors


@needs_3d
def test_3d_adaptive_band_is_split_at_the_rows_of_an_impedance_groups_data(tmp_path):
    """An impedance group's object law enters the Robin coefficient only (its data at B = 0), and its rows split an
    adaptive band as a region's do: the band of 15 to 60 MHz across the 30 MHz row is split there, each interval
    converges with no pole of its model in the band (the line has no resonance there), there is no self-resonance and
    no non-passive pole, the merged model matches direct solves to the tolerance, and fullwave.small_signal lists the
    material with its group. Without the split one model put three poles at 31.6 to 33.8 MHz, next to the row."""
    fw, ad, errors = _adaptive_across_the_row(_impedance_line(tmp_path / "line"), tmp_path)
    ss = fw["small_signal"]["copper_ibc"]
    assert ss["boundary_groups"] == ["plate_bottom", "plate_top"], ss
    assert ss["regions"] == [] and ss["dispersive"] is True and ss["magnetic_loss"] is True, ss
    _assert_split_at_the_row(fw, ad, errors)


# A thin conducting magnetic layer across the same line with PEC plates (the benchmark's sheet group on the interior
# faces x = 0.15 m), made of an object law with the same data and rows. Its thickness is about three skin depths at
# 30 MHz, so its permeability enters the sheet admittance Y_s = -(2i/eta_m) tan(k_m d/2) at leading order (a layer
# much thinner than its skin depth has Y_s = sigma d, whatever its permeability). The sheet carries all of Re Z: in
# the shunt-admittance closed form of the benchmark, Re Z is 0.13, 0.17 and 0.20 ohm at 15, 30 and 60 MHz with the
# data, and 0.10 ohm with mu_r = 1.
SHEET = {"i": 3, "sigma": 1.0e4, "d": 5.0e-4}


def _sheet_line(wd, rows=ROBIN_ROWS):
    import fw3d_robin_validation as robin
    mu = lambda f, B=0.0: complex(ref.debye(f, 30.0, 4.0, 3.0e7))  # noqa: E731
    doc, _ = robin.build(wd, termination="pec", plates="pec", nx=6, order=1, sheet=SHEET)
    doc["materials"]["film"] = C.obj(mu, mu, f_rows=rows, sigma_S_m=SHEET["sigma"])
    doc["fullwave"].pop("frequencies", None)
    return doc


@needs_3d
def test_3d_adaptive_band_is_split_at_the_rows_of_a_sheet_groups_data(tmp_path):
    """A sheet group's object law (its data at B = 0 in the sheet admittance) splits an adaptive band at its rows as an
    impedance group's does, with the same checks: split at the 30 MHz row, each interval converged with no pole in the
    band, no self-resonance and no non-passive pole, the merged model against direct solves to the tolerance, and
    fullwave.small_signal lists the material with its group and no region."""
    fw, ad, errors = _adaptive_across_the_row(_sheet_line(tmp_path / "line"), tmp_path)
    ss = fw["small_signal"]["film"]
    assert ss["boundary_groups"] == ["film"], ss
    assert ss["regions"] == [] and ss["dispersive"] is True and ss["magnetic_loss"] is True, ss
    _assert_split_at_the_row(fw, ad, errors)
