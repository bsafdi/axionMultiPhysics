"""Independent reference of the object B-H table law (``"bh": {"law": "table", ...}``), in Python with scipy.

The law is specified in docs/design_format.md (object ``bh``) and in the design detail of the change that adds it. This
module computes, from the same table, what the C++ law must give: the magnetization M = B/mu0 - H of the rows, the
isotonic fit of M within the resolution, the scale H* of the interpolation variable s = asinh(H/H*), the monotone cubic
of M against s (scipy's PchipInterpolator slopes: Fritsch-Butland inside, the three-point end rule at the first node;
at the last node the exponential-approach rule, built with scipy's CubicHermiteSpline), the inverse H(B) of
that interpolant (Brent's method to round-off; the C++ law is its resampled cubic, within the resampling bound), the
initial relative permeability, the continuation beyond the data ("saturation": the derivative dH/dB rises linearly
from its last value to 1/mu0 over the last data interval in B, then stays there; "approach_to_saturation":
M = Ms (1 - a/H - b/H^2) matched in value and slope at the last row) and the checks.

``python tests/reference/bh_object_table_reference.py --write`` writes cpp/tests/data/bh_object_table_reference.json,
which cpp/tests/test_bh_object_table.cpp reads; tests/test_bh_object_grammar.py checks that the file is this module's
output. Never edit the file by hand.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.optimize import brentq

MU0 = 1.25663706212e-6  # H/m, as cpp/include/axionmultiphysics/units.hpp
NU_VAC = 1.0 / MU0
DEFAULT_RESOLUTION = 1e-3  # of the largest |value| of a column
ENDS_BEFORE_SATURATION = 10.0  # last-row differential relative permeability above which the warning is given
LOG_SLOPE_LAST = 0.05  # or: d ln M / d ln H at the last row above this
FIRST_ROW_FRACTION = 0.1  # the first row's share of the last row's M above which the initial slope is undetermined
MU_R_INITIAL_MAX = 2e6
J_MAX_T = 4.0
SLOPE_MISMATCH = 0.1

COLUMNS = ("B_T", "M_A_m", "J_T")


def froehlich(Js_T: float, mu_r: float):
    """The Froehlich-Kennelly law M(H) = Ms H / (a + H), Ms = Js/mu0, with initial relative permeability mu_r
    (Froehlich 1881, Kennelly 1891): returns (M(H), dM/dH(H))."""
    Ms = Js_T / MU0
    a = Ms / (mu_r - 1.0)
    return (lambda H: Ms * np.asarray(H, float) / (a + np.asarray(H, float)),
            lambda H: Ms * a / (a + np.asarray(H, float)) ** 2)


def langevin(Js_T: float, mu_r: float):
    """The Langevin function M = Ms L(H/a), L(x) = coth x - 1/x (Langevin 1905; the anhysteretic curve of the
    Jiles-Atherton model, Jiles and Atherton 1986), initial relative permeability mu_r: a = Ms/(3 (mu_r - 1))."""
    Ms = Js_T / MU0
    a = Ms / (3.0 * (mu_r - 1.0))

    def M(H):
        x = np.asarray(H, float) / a
        xs = np.where(np.abs(x) < 1e-4, 1.0, x)
        return Ms * np.where(np.abs(x) < 1e-4, x / 3.0 - x ** 3 / 45.0, 1.0 / np.tanh(xs) - 1.0 / xs)
    return M


def s_shaped(Js_T: float, mu_r: float, ratio: float = 8.0):
    """A generic S-shaped curve with a 1/H^2 approach to saturation: Froehlich-Kennelly in x = (H/a)(1 + H/h1),
    h1 = 4 a / ratio^2 (initial slope Ms/a; a Rayleigh-like rise to a maximum permeability several times larger)."""
    Ms = Js_T / MU0
    a = Ms / (mu_r - 1.0)
    h1 = 4.0 * a / ratio ** 2

    def M(H):
        x = (np.asarray(H, float) / a) * (1.0 + np.asarray(H, float) / h1)
        return Ms * x / (1.0 + x)
    return M


def isotonic(y: np.ndarray) -> np.ndarray:
    """Pool-adjacent-violators: the non-decreasing sequence closest to y in least squares (equal weights)."""
    blocks: list[list[float]] = []  # [sum, count]
    for v in y:
        blocks.append([float(v), 1.0])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s, c = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += c
    out = []
    for s, c in blocks:
        out += [s / c] * int(c)
    return np.array(out)


def end_slope(h1: float, h2: float, d1: float, d2: float) -> float:
    """The slope in s at the last node from the last two secants d1 (interval h1) and d2 (interval h2): exact for
    M = c0 - c1 exp(-k s); the limited three-point rule when the secants do not decay."""
    if d1 <= 0.0:
        return 0.0
    if d2 <= d1:
        return min(((2.0 * h1 + h2) * d1 - h1 * d2) / (h1 + h2), 3.0 * d1)
    k = math.log(d2 / d1) / (0.5 * (h1 + h2))
    x = k * h1
    return d1 * x / math.expm1(x)


class TableLaw:
    """The reference of one object table. ``rows``: the user's H_A_m and second column; ``column``: B_T, M_A_m or J_T."""

    def __init__(self, H_A_m, values, column="B_T", resolution=None, repair=None, out_of_range="saturation",
                 Ms_A_m=None):
        H = np.asarray(H_A_m, float)
        v = np.asarray(values, float)
        if column == "B_T":
            M = v / MU0 - H
        elif column == "M_A_m":
            M = v.copy()
        else:
            M = v / MU0
        res = {"H_A_m": DEFAULT_RESOLUTION * np.abs(H).max(), column: DEFAULT_RESOLUTION * np.abs(v).max()}
        res.update(resolution or {})
        self.res_M = {"B_T": res["B_T"] / MU0 + res["H_A_m"] if column == "B_T" else 0.0,
                      "M_A_m": res.get("M_A_m", 0.0), "J_T": res.get("J_T", 0.0) / MU0}[column]
        if H[0] == 0.0:
            M[0] = 0.0  # a row at H = 0 must have a zero second column within the resolution (checked by the parser)
            self.origin_added = False
        else:
            H = np.concatenate([[0.0], H])
            M = np.concatenate([[0.0], M])
            self.origin_added = True
        self.M_raw = M.copy()
        run = np.maximum.accumulate(M)
        drops = run - M
        self.largest_drop = float(drops.max())
        off = 1 if self.origin_added else 0
        self.drop_rows = [int(i) - off for i in np.nonzero(drops > self.res_M * (1 + 1e-12))[0]]
        self.refused = self.largest_drop > self.res_M * (1 + 1e-12) and repair != "monotone_fit"
        res_H = res["H_A_m"]
        self.resolution_needed = {"B_T": MU0 * (self.largest_drop - res_H), "M_A_m": self.largest_drop,
                                  "J_T": MU0 * self.largest_drop}[column]
        if self.largest_drop > 0.0 and not self.refused:
            M = np.maximum(isotonic(M), 0.0)
        self.largest_change = float(np.abs(M - self.M_raw).max())
        self.rows_changed = int(np.count_nonzero(M[off:] != self.M_raw[off:]))
        self.flat_segments = int(np.count_nonzero(np.diff(M) == 0.0))
        self.row_count = len(v)
        self.H, self.M = H, M
        half = M.max() / 2.0
        i = int(np.argmax(M >= half))
        self.H_star = H[i - 1] + (H[i] - H[i - 1]) * (half - M[i - 1]) / (M[i] - M[i - 1])
        self.s = np.arcsinh(H / self.H_star)
        slopes = PchipInterpolator(self.s, M).derivative()(self.s)
        h, d = np.diff(self.s), np.diff(M) / np.diff(self.s)
        slopes[-1] = end_slope(float(h[-1]), float(h[-2]), float(d[-1]), float(d[-2]))
        self.P = CubicHermiteSpline(self.s, M, slopes)
        self.dP = self.P.derivative()
        self.H_N, self.M_N = float(H[-1]), float(M[-1])
        self.B_N = MU0 * (self.H_N + self.M_N)
        self.q_N = float(self.dP(self.s[-1])) / math.hypot(self.H_N, self.H_star)
        self.g_N = 1.0 / (MU0 * (1.0 + self.q_N))
        self.zero_initial_slope = float(self.dP(0.0)) == 0.0
        self.g_0 = 1.0 / (MU0 * (1.0 + float(self.dP(0.0)) / self.H_star))
        self.mu_r_initial = 1.0 / (MU0 * self.g_0)
        self.mu_r_differential_last = 1.0 + self.q_N
        self.log_slope_last = self.q_N * self.H_N / self.M_N
        self.mu_r_first_row = 1.0 + float(M[1]) / float(H[1])
        self.first_row_fraction = float(M[1]) / self.M_N
        B_prev = MU0 * (float(H[-2]) + float(M[-2]))
        self.L_B = self.B_N - B_prev
        self.out_of_range = out_of_range
        if out_of_range == "approach_to_saturation":
            self._tail(Ms_A_m, float(H[-2]), float(M[-2]))

    # ------------------------------------------------------------------------------------------ the interpolant
    def M_ref(self, H):
        return float(self.P(math.asinh(H / self.H_star)))

    def q_ref(self, H):
        return float(self.dP(math.asinh(H / self.H_star))) / math.hypot(H, self.H_star)

    def B_of_H(self, H):
        """B of the law at H >= 0: the interpolant within the data, the continuation beyond."""
        if H <= self.H_N:
            return MU0 * (H + self.M_ref(H))
        if self.out_of_range == "approach_to_saturation":
            return MU0 * (H + self.Mt(H))
        B_e = self.B_N + self.L_B
        H_e = self.H_N + 0.5 * (self.g_N + NU_VAC) * self.L_B
        if H >= H_e:
            return B_e + MU0 * (H - H_e)
        # in the blend H = H_N + g_N d + (nu - g_N) d^2 / (2 L): solve for d >= 0
        a2 = (NU_VAC - self.g_N) / (2.0 * self.L_B)
        c = H - self.H_N
        d = 2.0 * c / (self.g_N + math.sqrt(self.g_N ** 2 + 4.0 * a2 * c))
        return self.B_N + d

    def H_of_B(self, B):
        """The inverse, to round-off: within the data the inverse of the interpolant; beyond, the continuation."""
        if B <= 0.0:
            return 0.0
        if B <= self.B_N:
            f = lambda h: MU0 * (h + self.M_ref(h)) - B  # noqa: E731
            if f(self.H_N) <= 0.0:  # B is the last row's to rounding (the spline's value at its end node rounds)
                return self.H_N
            return brentq(f, 0.0, self.H_N, xtol=1e-300, rtol=8.9e-16, maxiter=500)
        d = B - self.B_N
        if self.out_of_range == "approach_to_saturation":
            lo = max(self.H_N, B / MU0 - self.Ms)
            hi = B / MU0 - self.M_N
            return brentq(lambda h: MU0 * (h + self.Mt(h)) - B, lo, hi, xtol=1e-300, rtol=8.9e-16, maxiter=500)
        if d <= self.L_B:
            return self.H_N + self.g_N * d + (NU_VAC - self.g_N) * d * d / (2.0 * self.L_B)
        H_e = self.H_N + 0.5 * (self.g_N + NU_VAC) * self.L_B
        return H_e + NU_VAC * (d - self.L_B)

    def dHdB(self, B):
        if B <= self.B_N:
            return 1.0 / (MU0 * (1.0 + self.q_ref(self.H_of_B(B))))
        d = B - self.B_N
        if self.out_of_range == "approach_to_saturation":
            return 1.0 / (MU0 * (1.0 + self.dMt(self.H_of_B(B))))
        if d <= self.L_B:
            return self.g_N + (NU_VAC - self.g_N) * d / self.L_B
        return NU_VAC

    @property
    def J_continued_T(self):
        """mu0 times the constant magnetization of the "saturation" continuation."""
        return MU0 * (self.M_N + 0.5 * (NU_VAC - self.g_N) * self.L_B)

    # ------------------------------------------------------------------------------------------ the analytic tail
    def _tail(self, Ms, H1, M1):
        HN, MN, qN = self.H_N, self.M_N, self.q_N
        if Ms is not None:
            u = 1.0 - MN / Ms
            v = qN * HN / Ms
            self.Ms, self.a, self.b = float(Ms), HN * (2.0 * u - v), HN * HN * (v - u)
            self.Ms_source = "given"
        else:
            A = np.array([[1.0, -1.0 / HN, -1.0 / HN ** 2], [0.0, 1.0 / HN ** 2, 2.0 / HN ** 3],
                          [1.0, -1.0 / H1, -1.0 / H1 ** 2]])
            p, q, r = np.linalg.solve(A, np.array([MN, qN, M1]))
            self.Ms, self.a, self.b = float(p), float(q / p), float(r / p)
            self.Ms_source = "fitted"
        self.tail_valid = self.Ms > MN and self.a >= 0.0

    def Mt(self, H):
        return self.Ms * (1.0 - self.a / H - self.b / (H * H))

    def dMt(self, H):
        return self.Ms * (self.a / (H * H) + 2.0 * self.b / H ** 3)

    # ------------------------------------------------------------------------------------------ the checks
    def warnings(self):
        out = []
        J_max = MU0 * self.M_N
        J_sat = MU0 * self.Ms if self.out_of_range == "approach_to_saturation" else 0.0
        if self.mu_r_initial > MU_R_INITIAL_MAX or J_max > J_MAX_T or J_sat > J_MAX_T:
            out.append("law.units_suspect")
        if self.mu_r_differential_last > ENDS_BEFORE_SATURATION or self.log_slope_last > LOG_SLOPE_LAST:
            out.append("law.ends_before_saturation")
        if (self.zero_initial_slope and self.M_N > 0) or self.first_row_fraction > FIRST_ROW_FRACTION:
            out.append("law.initial_slope_undetermined")
        if self.largest_drop > self.res_M * (1 + 1e-12) and not self.refused:
            out.append("law.below_vacuum")  # repaired
        elif 0.0 < self.largest_drop and self.rows_changed > max(3, 0.1 * self.row_count):
            out.append("law.below_vacuum")  # a fit of many rows within the resolution
        return out


# ---------------------------------------------------------------------------------------------- the cases
def _logspace(a, b, n):
    return [float(x) for x in np.logspace(a, b, n)]


def cases() -> list[dict]:
    """The tables of the C++ test, each with its bh object."""
    out = []
    # 1. the coarsely sampled soft curve of the design note's comparison (13 rows of a typical data sheet)
    M, _ = froehlich(0.8, 3e4)
    H = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1e3, 1e4, 1e5]
    out.append({"name": "soft_13_rows", "bh": {"law": "table", "H_A_m": H, "B_T": [MU0 * (h + float(M(h))) for h in H]}})
    # 2. the same curve as M and as J, without the origin row
    out.append({"name": "soft_13_rows_M", "bh": {"law": "table", "H_A_m": H[1:], "M_A_m": [float(M(h)) for h in H[1:]]}})
    out.append({"name": "soft_13_rows_J", "bh": {"law": "table", "H_A_m": H[1:], "J_T": [MU0 * float(M(h)) for h in H[1:]]}})
    # 3. an initial relative permeability of 1e6 (B_T rows)
    M6, _ = froehlich(1.6, 1e6)
    H6 = [0.0] + _logspace(-2, 5, 22)
    out.append({"name": "mu_r_1e6", "bh": {"law": "table", "H_A_m": H6, "B_T": [MU0 * (h + float(M6(h))) for h in H6]}})
    # 4. the pot-core steel of the solve tests: Js 2 T, initial mu_r 1e4, to 1e6 A/m and to 2e3 A/m
    Mp, _ = froehlich(2.0, 1e4)
    Hp = [0.0] + _logspace(0, 6, 19)
    out.append({"name": "steel_to_1e6", "bh": {"law": "table", "H_A_m": Hp, "B_T": [MU0 * (h + float(Mp(h))) for h in Hp]}})
    Hs = [0.0] + _logspace(0, math.log10(2e3), 11)
    out.append({"name": "steel_to_2e3", "bh": {"law": "table", "H_A_m": Hs, "B_T": [MU0 * (h + float(Mp(h))) for h in Hs]}})
    out.append({"name": "steel_to_2e3_error", "bh": dict(out[-1]["bh"], out_of_range="error")})
    # 5. the approach-to-saturation tail, Ms given and fitted (rows to 2e4 A/m)
    Ha = [0.0] + _logspace(0, math.log10(2e4), 14)
    Ba = [MU0 * (h + float(Mp(h))) for h in Ha]
    out.append({"name": "tail_given", "bh": {"law": "table", "H_A_m": Ha, "B_T": Ba,
                                             "out_of_range": "approach_to_saturation", "Ms_A_m": 2.0 / MU0}})
    out.append({"name": "tail_fitted", "bh": {"law": "table", "H_A_m": Ha, "B_T": Ba, "out_of_range": "approach_to_saturation"}})
    # 6. a noisy near-saturation table: M falls by 40 % of the default resolution between two rows
    Hn = [0.0] + _logspace(0, 5, 16)
    Mn = [float(Mp(h)) for h in Hn]
    Bn = [MU0 * (h + m) for h, m in zip(Hn, Mn)]
    res_M = 1e-3 * max(Bn) / MU0 + 1e-3 * max(Hn)
    Mn[-3] = Mn[-4] - 0.4 * res_M
    Mn[-2] = Mn[-4] - 0.1 * res_M
    out.append({"name": "noisy_within_resolution", "bh": {"law": "table", "H_A_m": Hn, "B_T": [MU0 * (h + m) for h, m in zip(Hn, Mn)]}})
    # 7. a tanh curve whose last rows are flat to the last bit (M constant): the derivative bound with flat segments
    Ht = [0.0] + _logspace(-1, 5, 25)
    out.append({"name": "tanh_flat_end", "bh": {"law": "table", "H_A_m": Ht, "M_A_m": [1.2e6 * math.tanh(h / 120.0) for h in Ht]}})
    # 8. equal-M rows 0.7 A/m apart after 1e5 A/m: closely spaced flat segments, whose secant carries rounding
    Hf = [0.0] + _logspace(0, 5, 16)
    Mf = [float(Mp(h)) for h in Hf]
    Hf += [1e5 + 0.7 * k for k in range(1, 40)]
    Mf += [Mf[-1]] * 39
    out.append({"name": "flat_rows_dense", "bh": {"law": "table", "H_A_m": Hf, "M_A_m": Mf}})
    # 9. the 13-row soft sheet with the fitted approach-to-saturation tail (the last slope from the exponential rule)
    out.append({"name": "soft_13_rows_tail_fitted", "bh": dict(out[0]["bh"], out_of_range="approach_to_saturation")})
    # 10. an onset steeper than quadratic, rows from 10 A/m: the end rule at the first node gives a zero slope
    Ho = [0.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 1e3, 1e4]
    out.append({"name": "threshold_onset", "bh": {"law": "table", "H_A_m": Ho,
                                                  "M_A_m": [1.2e6 * math.tanh((50.0 * h + (h / 40.0) ** 3 * 4e4) / 1.2e6) for h in Ho]}})
    # 11. a sheet rounded to 1 mT of a low-permeability material (Js 1 T, mu_r 80): the first rows read B = 0.000
    M80, _ = froehlich(1.0, 80.0)
    Hr = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1e3, 1e4, 1e5]
    out.append({"name": "rounded_1mT_mu_80", "bh": {"law": "table", "H_A_m": Hr,
                                                    "B_T": [round(MU0 * (h + float(M80(h))), 3) for h in Hr]}})
    # 12. a low-permeability core material (Js 1 T, mu_r 60) whose table stops at 75 % of saturation
    M60, _ = froehlich(1.0, 60.0)
    Hc = [0.0] + _logspace(math.log10(40.0), math.log10(4e4), 13)
    out.append({"name": "powder_core_to_4e4", "bh": {"law": "table", "H_A_m": Hc, "B_T": [MU0 * (h + float(M60(h))) for h in Hc]}})
    # 13. the Langevin curve (Js 1.6 T, initial mu_r 5e3), 25 log rows 1 to 1e5 A/m
    ML = langevin(1.6, 5e3)
    HL = [0.0] + _logspace(0, 5, 25)
    out.append({"name": "langevin_25", "bh": {"law": "table", "H_A_m": HL, "M_A_m": [float(ML(h)) for h in HL]}})
    # 14. an S-shaped curve with a 1/H^2 approach (Js 1.6 T, initial mu_r 5e3), rows from a thirtieth of its knee
    MS_ = s_shaped(1.6, 5e3)
    a_s = 1.6 / MU0 / (5e3 - 1.0)
    HS = [0.0] + _logspace(math.log10(a_s / 30.0), 5, 20)
    out.append({"name": "s_shaped_1_over_H2", "bh": {"law": "table", "H_A_m": HS, "M_A_m": [float(MS_(h)) for h in HS]}})
    # 15. a dense table with measurement noise within the default resolution (200 rows, deterministic noise)
    out.append({"name": "dense_noisy_within_resolution", "bh": {"law": "table", **dense_noisy()}})
    return out


def dense_noisy(rows: int = 200, amplitude: float = 0.25) -> dict:
    """The pot-core steel (Js 2 T, mu_r 1e4) at `rows` rows equally spaced from 1 A/m to 2e4 A/m, with a
    deterministic noise of `amplitude` times the default resolution of M on each row's M (given as M_A_m)."""
    Mp, _ = froehlich(2.0, 1e4)
    H = [1.0 + (2e4 - 1.0) * i / (rows - 1) for i in range(rows)]
    M0 = [float(Mp(h)) for h in H]
    res = DEFAULT_RESOLUTION * max(M0)
    return {"H_A_m": H, "M_A_m": [m + amplitude * res * math.sin(2.399963 * (i + 1)) for i, m in enumerate(M0)]}


def reference(case: dict) -> dict:
    bh = case["bh"]
    col = next(c for c in COLUMNS if c in bh)
    law = TableLaw(bh["H_A_m"], bh[col], col, bh.get("resolution"), bh.get("repair"),
                   bh.get("out_of_range", "saturation"), bh.get("Ms_A_m"))
    B_N = law.B_N
    Bs = sorted(set([float(x) for x in np.linspace(0.0, B_N, 41)[1:]] +
                    [float(B_N * f) for f in (1e-6, 1e-4, 1e-2, 0.3, 0.7, 0.99, 0.999999)]))
    beyond = [B_N * (1 + 1e-9), B_N + 0.25 * law.L_B, B_N + 0.75 * law.L_B, B_N + 1.5 * law.L_B, B_N + 3.0, 50.0, 1e4]
    pts = [{"B_T": b, "H_A_m": law.H_of_B(b), "dHdB": law.dHdB(b)} for b in Bs]
    cont = [{"B_T": b, "H_A_m": law.H_of_B(b), "dHdB": law.dHdB(b)} for b in beyond]
    out = {"name": case["name"], "bh": bh, "H_star_A_m": law.H_star, "mu_r_initial": law.mu_r_initial,
           "B_data_max_T": B_N, "H_data_max_A_m": law.H_N, "mu_r_differential_last": law.mu_r_differential_last,
           "origin_added": law.origin_added, "largest_drop_A_m": law.largest_drop, "largest_change_A_m": law.largest_change,
           "rows_changed": law.rows_changed, "flat_segments": law.flat_segments,
           "log_slope_last": law.log_slope_last, "mu_r_first_row": law.mu_r_first_row,
           "first_row_fraction": law.first_row_fraction, "warnings": sorted(law.warnings()), "inside": pts, "beyond": cont}
    if law.out_of_range == "approach_to_saturation":
        out["tail"] = {"Ms_A_m": law.Ms, "a_A_m": law.a, "b_A2_m2": law.b, "Ms_source": law.Ms_source}
    else:
        out["J_continued_T"] = law.J_continued_T
        out["B_blend_end_T"] = B_N + law.L_B
    if case["name"] == "noisy_within_resolution":
        out["isotonic_M_A_m"] = [float(m) for m in law.M[1:]] if law.origin_added else [float(m) for m in law.M]
    return out


def document() -> dict:
    return {"description": "Generated by tests/reference/bh_object_table_reference.py; do not edit.",
            "mu0": MU0, "cases": [reference(c) for c in cases()]}


OUT = Path(__file__).resolve().parents[2] / "cpp" / "tests" / "data" / "bh_object_table_reference.json"

if __name__ == "__main__":
    doc = document()
    text = json.dumps(doc, indent=1, sort_keys=False) + "\n"
    if "--write" in sys.argv:
        OUT.write_text(text, encoding="utf-8")
        print(f"wrote {OUT}")
    else:
        sys.stdout.write(text[:2000])
