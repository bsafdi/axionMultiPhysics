"""Independent reference solver: a saturating spherical shell (or solid sphere) in an axisymmetric harmonic background.

There is no closed form once the material saturates: the nonlinearity couples the Legendre orders. This module solves
the problem by a method that shares nothing with the engines (which use the vector potential, triangles or
tetrahedra, MFEM and a mapped or mapped-exterior boundary), with numpy and scipy only:

* **Formulation: the total magnetic scalar potential** (the dual of the engines' vector potential). With no current
  in the region, H = -grad psi; psi = psi_bg + phi, where psi_bg = -(1/mu0) sum_l beta_l r^l P_l(cos theta) is the
  background's potential (`nonlinear_magnetic_reference.Background`) and phi the reaction, which vanishes at
  infinity. The law is used in its inverse form B = B(|H|) H/|H| (`Law.B_of_H`), at the **total** field
  H = H_bg - grad phi.
* **Variational form.** phi minimizes the convex functional
      Pi(phi) = int_{r<R} [w*(|H_bg - grad phi|) - w*(|H_bg|) + mu0 H_bg . grad phi] dV
                + (mu0 / 2) sum_l (l + 1)/R int_{r=R} phi_l^2 P_l^2 dS
  over the ball r < R that holds the body (w* = int_0^H B dH' is the co-energy density; in vacuum the integrand is
  mu0 |grad phi|^2 / 2, so the background enters only where the material is). Its first variation is
  int (mu0 H_bg - B(H)) . grad v dV + exterior term = 0, that is, div B = 0 inside, the continuity of the normal B and
  of psi at every interface (natural conditions of the weak form), and B_r continuous at r = R with the exterior
  field. The background term mu0 H_bg . grad phi and the exterior term come from moving the background's flux
  through r = R to a volume integral (H_bg is divergence-free in the ball).
* **Exterior: the exact multipole expansion, matched at r = R** (`outer` times the outer radius b, 1.5 by default):
  outside R the reaction is sum_l phi_l(R) (R/r)^(l+1) P_l(cos theta), whose Dirichlet-to-Neumann map
  d(phi_l)/dr = -(l+1)/R phi_l gives the exterior term above, with the orders l = 0..L (`dtn_order`).
* **Discretization: finite elements on the tensor grid of spherical coordinates (r, theta)**, Lagrange polynomials of
  degree p (1 or 2) in each variable, the material interfaces r = a and r = b on grid lines, the polar axis and the
  origin handled by the volume weight 2 pi r^2 sin(theta) (the nodes at r = 0 are one unknown), Gauss-Legendre
  quadrature with p + 2 points in each variable (more on request). This is the conservative (variational) form of a
  finite-difference scheme on the (r, theta) grid that the design note asks for: it keeps the functional, so that
  Newton's method has a merit function, and it puts the interfaces on grid lines without special stencils.
* **Newton's method** on the discrete functional (which is convex for every monotone law): tangent dB/dH =
  (B/H) I + (dB/dH - B/H) h h^T at the total field, a backtracking Armijo line search on Pi with a round-off margin,
  started from the solution with the law's initial permeability, stopped on the residual relative to the residual at
  phi = 0 (the background's drive). Sparse direct solves (SuperLU).

Outputs (`ShellSolution`): the cavity's multipole coefficients from the potential on r = a (the field anywhere in the
cavity, its centre value, its gradient), the exterior multipoles from the potential on r = R (the dipole moment, the
reaction ratio of each order), the field anywhere by finite-element interpolation, volume statistics of |B| in the
material, Pi and the Newton history. `refine` runs a sequence of grids and gives Richardson-extrapolated values with
the observed order and an error estimate.

Checks (tests/test_nonlinear_shell_solver.py; the record of the convergence study is
benchmarks/records/nonlinear_shell_solver.json, written by `python benchmarks/nonlinear_shell_solver.py`):
the linear shell against its closed form and the exact response of each multipole order, at the expected order of
convergence; the saturating solid sphere against the ellipsoid closed form of `nonlinear_magnetic_reference`;
self-convergence of the saturating shell in a uniform and in a gradient background; independence of R and L.

Accuracy (measured; benchmarks/records/nonlinear_shell_solver.json, n = theta elements, the radial counts doubling
with n; order 2):

* Closed forms. Linear shell (mu_r 1000, a/b = 0.8): B_in/B0 converges at order 4.00 (order 1: 2.00), error 5.9e-10
  absolute (6e-8 relative) at n = 128; the order-2 multipole's transmission and reaction at order 4.0, relative errors
  1.6e-6 and 2.4e-9 at n = 128. Saturating solid sphere (knee mu_r 1000, B_sat 2 T; B0 = 0.3, 1, 3 T): the dipole
  moment converges at order 4.0 to the ellipsoid closed form, relative error 1.7e-9 to 2.7e-10 at n = 128.
* Saturating shells (a/b = 0.8, about half of the iron saturated; no closed form). Successive differences between
  n = 128 and n = 256, relative to the value: knee law in a 0.3 T uniform field, cavity B 1.3e-5, dipole 2.1e-6;
  knee law in 0.3 T with 0.6 T/m, cavity B 3.6e-6, cavity gradient 4.2e-6, dipole 3.3e-6; the continuously
  differentiable table law of `c1_table_law` in 0.2 T with 0.4 T/m, 2.4e-6, 4.8e-6, 9.0e-7, at a steadier observed
  order (2.7 to 3.9 over the last three grids, against irregular coarse-grid convergence for the knee law, whose
  dH/dB jumps by mu_r across the saturation front). Take the last difference as the error of the finest value.
* Exterior: R = 1.25 b, 1.5 b and 2 b and L = 40, 80, 128 agree to 1.8e-8 in the cavity field of the knee shell.
* Cost (one core): n = 128 in 20 to 80 s, n = 256 in 2 to 15 min; Newton takes 10 to 15 iterations for the table
  laws and 50 to 100 for the knee law at n = 256 (the active set of saturated quadrature points settles slowly).

Units: SI (m, T, A/m, J).
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nonlinear_magnetic_reference import (MU0, Background, KneeLaw, Law, LinearLaw, TableLaw,  # noqa: E402
                                          ellipsoid_axial, legendre, linear_shell_multipole, linear_shell_shielding)

__all__ = ["solve_shell", "ShellSolution", "refine", "convergence_study", "c1_table_law", "legacy_table_law"]


# ------------------------------------------------------------------------------------------- 1D Lagrange tables
def _lagrange(p: int, x: np.ndarray):
    """Values and derivatives of the p+1 equispaced Lagrange polynomials on [0, 1] at x: arrays (p+1, len(x))."""
    nodes = np.linspace(0.0, 1.0, p + 1)
    x = np.asarray(x, dtype=float)
    L = np.ones((p + 1, x.size))
    dL = np.zeros((p + 1, x.size))
    for k in range(p + 1):
        others = [m for m in range(p + 1) if m != k]
        denom = np.prod([nodes[k] - nodes[m] for m in others])
        for m in others:
            L[k] *= (x - nodes[m])
        L[k] /= denom
        for j in others:
            term = np.ones(x.size)
            for m in others:
                if m != j:
                    term *= (x - nodes[m])
            dL[k] += term
        dL[k] /= denom
    return L, dL


def _gauss01(q: int):
    x, w = np.polynomial.legendre.leggauss(q)
    return 0.5 * (x + 1.0), 0.5 * w


# ------------------------------------------------------------------------------------------- the grid
class _Grid:
    """Tensor grid of (r, theta) elements; radial segments [0, a] (vacuum), [a, b] (material), [b, R] (vacuum)."""

    def __init__(self, a, b, R, n_seg, n_theta, p, q):
        self.a, self.b, self.R, self.p, self.q = a, b, R, p, q
        segs = []
        if a > 0:
            segs.append((0.0, a, n_seg[0], False))
        segs.append((a, b, n_seg[1], True))
        if R > b:
            segs.append((b, R, n_seg[2], False))
        lo, hi, mat = [], [], []
        for s0, s1, n, m in segs:
            x = np.linspace(s0, s1, n + 1)
            x[-1] = s1
            lo += list(x[:-1])
            hi += list(x[1:])
            mat += [m] * n
        self.r_lo, self.r_hi, self.mat = np.array(lo), np.array(hi), np.array(mat)
        self.n_r, self.n_t = len(lo), n_theta
        xi = np.linspace(0.0, 1.0, p + 1)
        rn = [0.0]
        for l0, h0 in zip(self.r_lo, self.r_hi):
            rn += list(l0 + (h0 - l0) * xi[1:])
        self.r_nodes = np.array(rn)
        self.r_nodes[-1] = R
        self.th_edges = np.linspace(0.0, math.pi, n_theta + 1)
        tn = [0.0]
        for k in range(n_theta):
            tn += list(self.th_edges[k] + (math.pi / n_theta) * xi[1:])
        self.th_nodes = np.array(tn)
        self.Nr, self.Nt = len(self.r_nodes), len(self.th_nodes)
        self.ndof = 1 + (self.Nr - 1) * self.Nt
        self.h_t = math.pi / n_theta
        self.gx, self.gw = _gauss01(q)
        self.L, self.dL = _lagrange(p, self.gx)
        K = (p + 1) ** 2
        self.K = K
        # local index k = kr (p+1) + kt
        self.kr = np.repeat(np.arange(p + 1), p + 1)
        self.kt = np.tile(np.arange(p + 1), p + 1)
        j0 = p * np.arange(n_theta)
        self._jt = j0[:, None] + self.kt[None, :]        # (n_t, K) theta node index per local dof

    def node_index_of_radius(self, r: float) -> int:
        i = int(np.argmin(np.abs(self.r_nodes - r)))
        if abs(self.r_nodes[i] - r) > 1e-12 * max(1.0, r):
            raise ValueError(f"r = {r} is not a grid line")
        return i

    def dofs(self, i_nodes: np.ndarray, j_nodes: np.ndarray) -> np.ndarray:
        return np.where(i_nodes == 0, 0, 1 + (i_nodes - 1) * self.Nt + j_nodes)

    def row(self, er: int):
        """Element row er: dofs (n_t, K), radial quadrature r_q (Q,), basis gradients Gr, Gt (K, Q), weights (n_t, Q),
        and theta at the quadrature points (n_t, Q). Q = q*q, quadrature index qr*q + qt."""
        p, q = self.p, self.q
        r0, r1 = self.r_lo[er], self.r_hi[er]
        hr = r1 - r0
        i = p * er + self.kr                                    # (K,)
        dofs = self.dofs(np.broadcast_to(i, (self.n_t, self.K)), self._jt)
        rq = r0 + hr * self.gx                                  # (q,)
        th = self.th_edges[:-1, None] + self.h_t * self.gx[None, :]   # (n_t, q)
        # tensor quadrature: (qr, qt) -> qr*q + qt
        r_Q = np.repeat(rq, q)                                  # (Q,)
        th_Q = np.repeat(th[:, None, :], q, axis=1).reshape(self.n_t, q * q)   # (n_t, Q): theta of qt
        w_Q = np.outer(self.gw, self.gw).ravel()                # (Q,)
        Lr, dLr = self.L[self.kr][:, :, None], self.dL[self.kr][:, :, None]   # (K, q, 1)
        Lt, dLt = self.L[self.kt][:, None, :], self.dL[self.kt][:, None, :]   # (K, 1, q)
        Gr = (dLr / hr * Lt).reshape(self.K, q * q)
        Gt = (Lr * dLt / self.h_t).reshape(self.K, q * q) / r_Q[None, :]
        W = 2.0 * math.pi * (r_Q ** 2)[None, :] * np.sin(th_Q) * hr * self.h_t * w_Q[None, :]
        return dofs, r_Q, th_Q, Gr, Gt, W

    def trace_projection(self, i_node: int, lmax: int, qd: int | None = None):
        """M[l, j] = int_0^pi P_l(cos theta) M_j(theta) sin(theta) dtheta for the theta basis M_j on the grid line
        i_node, with the matching dofs (Nt,)."""
        p = self.p
        qd = qd or max(p + 2, 8 + int(math.ceil(2.0 * lmax / self.n_t)))
        gx, gw = _gauss01(qd)
        L, _ = _lagrange(p, gx)
        th = self.th_edges[:-1, None] + self.h_t * gx[None, :]          # (n_t, qd)
        P, _ = legendre(lmax, np.cos(th))                                 # (lmax+1, n_t, qd)
        wt = self.h_t * gw[None, :] * np.sin(th)                          # (n_t, qd)
        M = np.zeros((lmax + 1, self.Nt))
        for kt in range(p + 1):
            contrib = np.einsum("lea,ea,a->le", P, wt, L[kt])             # (lmax+1, n_t)
            np.add.at(M, (slice(None), p * np.arange(self.n_t) + kt), contrib)
        dofs = self.dofs(np.full(self.Nt, i_node), np.arange(self.Nt))
        return M, dofs


# ------------------------------------------------------------------------------------------- solution
@dataclass
class ShellSolution:
    law: Law
    a: float
    b: float
    R: float
    background: Background
    grid: _Grid = field(repr=False)
    phi: np.ndarray = field(repr=False)
    dtn_order: int = 0
    converged: bool = False
    newton_iterations: int = 0
    relative_residual: float = float("nan")
    history: list = field(default_factory=list)
    coenergy_J: float = float("nan")
    seconds: float = 0.0
    material_stats: dict = field(default_factory=dict)

    # ---- multipoles
    def _trace_coefficients(self, r_line: float, lmax: int) -> np.ndarray:
        g = self.grid
        M, dofs = g.trace_projection(g.node_index_of_radius(r_line), lmax)
        return (2 * np.arange(lmax + 1) + 1) / 2.0 * (M @ self.phi[dofs])     # Legendre coefficients of phi(r_line, .)

    def cavity_coefficients(self, lmax: int = 12) -> np.ndarray:
        """gamma_l (T / m^(l-1)), l = 0..lmax: the cavity's total field is sum_l gamma_l grad(r^l P_l(cos theta)), as
        the background's is with beta_l. gamma_1 is B_z at the centre; 2 gamma_2 is dB_z/dz there."""
        if self.a <= 0:
            raise ValueError("a solid sphere has no cavity")
        c = self._trace_coefficients(self.a, lmax)
        out = np.array([self.background.beta.get(l, 0.0) for l in range(lmax + 1)], dtype=float)
        out -= MU0 * c / self.a ** np.arange(lmax + 1)
        out[0] = 0.0
        return out

    def exterior_coefficients(self, lmax: int | None = None) -> np.ndarray:
        """phi_l(R) (A), l = 0..lmax: outside r = R the reaction potential is sum_l phi_l(R) (R/r)^(l+1) P_l."""
        return self._trace_coefficients(self.R, self.dtn_order if lmax is None else lmax)

    def dipole_moment_A_m2(self) -> float:
        """m_z of the reaction (A m^2): its l = 1 potential is m cos(theta) / (4 pi r^2)."""
        return 4.0 * math.pi * self.R ** 2 * float(self.exterior_coefficients(1)[1])

    def reaction_ratio(self, l: int) -> float:
        """X_l: outside the body, psi_l = -(1/mu0) beta_l [r^l + X_l b^(2l+1) r^-(l+1)] P_l (needs beta_l != 0)."""
        phil = float(self.exterior_coefficients(l)[l])
        return -MU0 * phil * self.R ** (l + 1) / (self.background.beta[l] * self.b ** (2 * l + 1))

    # ---- fields
    def B_fe(self, rho, z, want_B: bool = True):
        """(B_rho, B_z) at points inside r <= R from the finite-element potential.

        Pointwise accuracy is that of grad phi, O(h^p), relative to the scale of H. In unsaturated high-permeability
        material H is small and B = mu H magnifies its error by mu_r: there, and for every comparison at tight
        tolerance, use the integral outputs (cavity and exterior multipoles, the co-energy), which converge faster."""
        g = self.grid
        rho, z = np.atleast_1d(np.asarray(rho, float)), np.atleast_1d(np.asarray(z, float))
        r, th = np.hypot(rho, z), np.arctan2(rho, z)
        if np.any(r > self.R * (1 + 1e-12)):
            raise ValueError("B_fe is for points with r <= R")
        er = np.clip(np.searchsorted(g.r_hi, r, side="left"), 0, g.n_r - 1)
        et = np.clip((th / g.h_t).astype(int), 0, g.n_t - 1)
        xr = (r - g.r_lo[er]) / (g.r_hi[er] - g.r_lo[er])
        xt = (th - g.th_edges[et]) / g.h_t
        Lr, dLr = _lagrange(g.p, xr)
        Lt, dLt = _lagrange(g.p, xt)
        gr = np.zeros_like(r)
        gt = np.zeros_like(r)
        for kr in range(g.p + 1):
            for kt in range(g.p + 1):
                d = g.dofs(g.p * er + kr, g.p * et + kt)
                ph = self.phi[d]
                gr += ph * dLr[kr] / (g.r_hi[er] - g.r_lo[er]) * Lt[kt]
                gt += ph * Lr[kr] * dLt[kt] / g.h_t
        rs = np.where(r > 0, r, 1.0)
        Hr_bg, Ht_bg = self.background.spherical(r, th)
        Hr, Ht = Hr_bg - gr, Ht_bg - gt / rs
        h = np.hypot(Hr, Ht)
        inmat = (r >= self.a) & (r <= self.b)
        mu = np.where(inmat, self.law.mu_secant(h), MU0) if want_B else 1.0
        Br, Bt = mu * Hr, mu * Ht
        return Br * np.sin(th) + Bt * np.cos(th), Br * np.cos(th) - Bt * np.sin(th)

    def H_fe(self, rho, z):
        """(H_rho, H_z) at points inside r <= R from the finite-element potential (what the method approximates
        directly, to O(h^p))."""
        return self.B_fe(rho, z, want_B=False)

    def B_cavity(self, rho, z, lmax: int = 40):
        """(B_rho, B_z) inside the cavity (r < a) from its multipole coefficients up to lmax. The series converges
        like (r/a)^l: near the cavity wall a saturated shell puts high orders into the field, so use it for
        r <= 0.9 a (`B_at` does) and the finite elements closer to the wall."""
        rho, z = np.atleast_1d(np.asarray(rho, float)), np.atleast_1d(np.asarray(z, float))
        return Background({l: float(c) for l, c in enumerate(self.cavity_coefficients(lmax)) if l > 0}).B(rho, z)

    def B_exterior(self, rho, z):
        """(B_rho, B_z) for r >= R: the background plus the reaction's multipoles."""
        rho, z = np.atleast_1d(np.asarray(rho, float)), np.atleast_1d(np.asarray(z, float))
        r, th = np.hypot(rho, z), np.arctan2(rho, z)
        c = self.exterior_coefficients()
        L = len(c) - 1
        P, dP = legendre(L, np.cos(th))
        dr = np.zeros_like(r)
        dt = np.zeros_like(r)
        for l in range(L + 1):
            f = c[l] * (self.R / r) ** (l + 1)
            dr += -(l + 1) / r * f * P[l]
            dt += f * (-np.sin(th)) * dP[l] / r
        Hr_bg, Ht_bg = self.background.spherical(r, th)
        Br, Bt = MU0 * (Hr_bg - dr), MU0 * (Ht_bg - dt)
        return Br * np.sin(th) + Bt * np.cos(th), Br * np.cos(th) - Bt * np.sin(th)

    def B_at(self, rho, z):
        """(B_rho, B_z) anywhere: cavity series for r <= 0.9 a, exterior series for r >= R, finite elements between."""
        rho, z = np.atleast_1d(np.asarray(rho, float)), np.atleast_1d(np.asarray(z, float))
        r = np.hypot(rho, z)
        out_r, out_z = np.zeros_like(r), np.zeros_like(r)
        m_cav = (r <= 0.9 * self.a) if self.a > 0 else np.zeros_like(r, dtype=bool)
        m_ext = r >= self.R
        m_fe = ~(m_cav | m_ext)
        for m, f in ((m_cav, self.B_cavity), (m_ext, self.B_exterior), (m_fe, self.B_fe)):
            if np.any(m):
                br, bz = f(rho[m], z[m])
                out_r[m], out_z[m] = br, bz
        return out_r, out_z


# ------------------------------------------------------------------------------------------- the solver
class _Problem:
    def __init__(self, law, a, b, background, n_theta, order, outer, n_radial, dtn_order, quad):
        if not (0 <= a < b):
            raise ValueError("need 0 <= a < b")
        if outer < 1:
            raise ValueError("outer >= 1 (R = outer * b)")
        self.law, self.a, self.b, self.bg = law, float(a), float(b), background
        R = float(outer) * b
        p = int(order)
        if p not in (1, 2):
            raise ValueError("order 1 or 2")
        if n_radial is None:
            h = b * math.pi / n_theta
            n_radial = (max(2, math.ceil(a / h)) if a > 0 else 0, max(2, math.ceil((b - a) / h)),
                        max(2, math.ceil((R - b) / h)) if R > b else 0)
        self.n_radial = tuple(int(x) for x in n_radial)
        self.g = _Grid(a, b, R, self.n_radial, n_theta, p, quad or p + 2)
        self.R = R
        self.L = int(dtn_order if dtn_order is not None else min(80, p * n_theta))
        g = self.g
        # constant part: vacuum stiffness and the exterior (DtN) term
        rows, cols, vals = [], [], []
        self.mrows = []
        for er in range(g.n_r):
            dofs, r_Q, th_Q, Gr, Gt, W = g.row(er)
            if g.mat[er]:
                Hr, Ht = background.spherical(r_Q[None, :], th_Q)
                hbg = np.hypot(Hr, Ht)
                self.mrows.append((dofs, Gr, Gt, W, Hr, Ht, law.coenergy(hbg)))
                continue
            Ke = MU0 * (np.einsum("eq,kq,lq->ekl", W, Gr, Gr) + np.einsum("eq,kq,lq->ekl", W, Gt, Gt))
            rows.append(np.repeat(dofs, g.K, axis=1).ravel())
            cols.append(np.tile(dofs, (1, g.K)).ravel())
            vals.append(Ke.ravel())
        M, bd = g.trace_projection(g.Nr - 1, self.L)
        lam = np.array([(l + 1) * (2 * l + 1) for l in range(self.L + 1)], dtype=float)
        Kd = MU0 * math.pi * R * (M.T * lam) @ M
        rows.append(np.repeat(bd, len(bd)))
        cols.append(np.tile(bd, len(bd)))
        vals.append(Kd.ravel())
        self.K_lin = sps.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                    shape=(g.ndof, g.ndof)).tocsr()

    def _material(self, phi, law, tangent: bool):
        """Residual vector, functional and (optionally) tangent of the material rows at phi, for the given law."""
        g = self.g
        res = np.zeros(g.ndof)
        Pi, scale = 0.0, 0.0
        rows, cols, vals = [], [], []
        stats = {"B_max_T": 0.0}
        for dofs, Gr, Gt, W, Hr_bg, Ht_bg, wbg in self.mrows:
            ph = phi[dofs]                                       # (n_t, K)
            gr = ph @ Gr                                         # (n_t, Q)
            gt = ph @ Gt
            Hr, Ht = Hr_bg - gr, Ht_bg - gt
            h = np.hypot(Hr, Ht)
            mus = law.mu_secant(h)
            Br, Bt = mus * Hr, mus * Ht
            fr, ft = W * (MU0 * Hr_bg - Br), W * (MU0 * Ht_bg - Bt)
            np.add.at(res, dofs, fr @ Gr.T + ft @ Gt.T)
            ws = law.coenergy(h)
            lin = MU0 * (Hr_bg * gr + Ht_bg * gt)
            Pi += float(np.sum(W * (ws - wbg + lin)))
            scale += float(np.sum(W * (np.abs(ws) + np.abs(wbg) + np.abs(lin))))
            stats["B_max_T"] = max(stats["B_max_T"], float(np.max(mus * h)))
            if tangent:
                mud = law.dBdH(h)
                hs = np.where(h > 0, h, 1.0)
                ur, ut = np.where(h > 0, Hr / hs, 0.0), np.where(h > 0, Ht / hs, 0.0)
                Gh = Gr[None, :, :] * ur[:, None, :] + Gt[None, :, :] * ut[:, None, :]   # (n_t, K, Q)
                Ke = (np.einsum("eq,kq,lq->ekl", W * mus, Gr, Gr) + np.einsum("eq,kq,lq->ekl", W * mus, Gt, Gt)
                      + np.einsum("eq,ekq,elq->ekl", W * (mud - mus), Gh, Gh))
                rows.append(np.repeat(dofs, g.K, axis=1).ravel())
                cols.append(np.tile(dofs, (1, g.K)).ravel())
                vals.append(Ke.ravel())
        K = None
        if tangent:
            K = sps.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                               shape=(g.ndof, g.ndof)).tocsr()
        return res, Pi, scale, K, stats

    def residual(self, phi, law=None):
        law = law or self.law
        r, Pi, scale, _, _ = self._material(phi, law, False)
        Kp = self.K_lin @ phi
        q = 0.5 * float(phi @ Kp)
        return r + Kp, Pi + q, scale + abs(q)

    def tangent(self, phi, law=None):
        law = law or self.law
        _, _, _, K, _ = self._material(phi, law, True)
        return (self.K_lin + K).tocsc()

    def stats(self, phi, thresholds=()):
        """|B| over the material's quadrature points: its maximum, the material volume, and the volume fraction
        above each threshold (a diagnostic of how much of the material is saturated; pointwise accuracy only)."""
        vol, above, Bmax = 0.0, {t: 0.0 for t in thresholds}, 0.0
        for dofs, Gr, Gt, W, Hr_bg, Ht_bg, _ in self.mrows:
            ph = phi[dofs]
            B = self.law.B_of_H(np.hypot(Hr_bg - ph @ Gr, Ht_bg - ph @ Gt))
            Bmax = max(Bmax, float(B.max()))
            vol += float(W.sum())
            for t in thresholds:
                above[t] += float(np.sum(W * (B > t)))
        out = {"B_max_T": Bmax, "volume_m3": vol}
        for t in thresholds:
            out[f"fraction_above_{t:g}_T"] = above[t] / vol
        return out


def solve_shell(law: Law, a: float, b: float, background: Background, n_theta: int = 64, order: int = 2,
                outer: float = 1.5, n_radial=None, dtn_order: int | None = None, quad: int | None = None,
                tol: float = 1e-11, max_newton: int = 200, initial: str = "linear",
                thresholds=()) -> ShellSolution:
    """Solve the shell a <= r <= b of `law` (a = 0: the solid sphere) in `background`.

    n_theta elements over theta in [0, pi]; radial elements of about the same size b pi / n_theta in each of the
    segments [0, a], [a, b] and [b, R] unless n_radial = (n_cavity, n_shell, n_outer) is given; R = outer * b;
    exterior orders 0..dtn_order (default min(80, order * n_theta)); `quad` Gauss points per variable (default
    order + 2); `initial` "linear" (the solution with the law's initial permeability) or "zero". Newton stops when
    the residual is below `tol` times the residual at phi = 0, or at its round-off floor: a full step that changed
    phi by less than 1e-13 of itself with the residual below 1e-8 (the floor grows with the number of unknowns:
    about 1e-11 at 1e4 of them)."""
    t0 = time.time()
    P = _Problem(law, a, b, background, n_theta, order, outer, n_radial, dtn_order, quad)
    g = P.g
    phi = np.zeros(g.ndof)
    r0, _, _ = P.residual(phi)
    ref = float(np.linalg.norm(r0))
    if initial == "linear":
        lin = LinearLaw(law.mu_initial() / MU0)
        rl, _, _ = P.residual(phi, lin)
        phi = spla.spsolve(P.tangent(phi, lin), -rl)
    elif initial != "zero":
        raise ValueError("initial: 'linear' or 'zero'")
    res, Pi, scale = P.residual(phi)
    hist = []
    converged = False
    it = 0
    rel = float(np.linalg.norm(res)) / ref if ref > 0 else 0.0
    if ref == 0 or rel <= tol:
        converged = True
    while not converged and it < max_newton:
        d = spla.spsolve(P.tangent(phi), -res)
        slope = float(res @ d)
        t = 1.0
        while True:
            rn, Pn, sn = P.residual(phi + t * d)
            if Pn <= Pi + 1e-4 * t * slope + 1e-13 * max(scale, sn):
                break
            t *= 0.5
            if t < 1e-12:
                raise RuntimeError(f"line search failed at Newton iteration {it} (slope {slope:.3e})")
        phi = phi + t * d
        res, Pi, scale = rn, Pn, sn
        it += 1
        rel = float(np.linalg.norm(res)) / ref
        upd = float(t * np.linalg.norm(d) / max(np.linalg.norm(phi), 1e-300))
        hist.append({"iteration": it, "step": t, "relative_residual": rel, "coenergy_J": Pi, "relative_update": upd})
        # converged: the residual below tol, or at its round-off floor (a full step that changed phi by less than
        # 1e-13 of itself, with the residual already below 1e-8 of the drive)
        if rel <= tol or (t == 1.0 and upd <= 1e-13 and rel <= 1e-8):
            converged = True
    sol = ShellSolution(law=law, a=float(a), b=float(b), R=P.R, background=background, grid=g, phi=phi,
                        dtn_order=P.L, converged=converged, newton_iterations=it, relative_residual=rel,
                        history=hist, coenergy_J=Pi, seconds=time.time() - t0)
    sol.material_stats = P.stats(phi, thresholds)
    sol.material_stats["dofs"] = g.ndof
    sol.material_stats["n_radial"] = list(P.n_radial)
    return sol


# ------------------------------------------------------------------------------------------- refinement
def refine(make, levels, quantities: dict) -> dict:
    """Solve `make(n_theta)` for each level (n_theta doubling) and extrapolate each quantity.

    quantities: name -> function(ShellSolution) -> float. Returns per quantity the values, the differences between
    successive levels, the observed order log2(|d_k-1| / |d_k|) of the last three levels, the Richardson value
    q_N + (q_N - q_N-1) / (2^p - 1) with that order, and the error estimate |Richardson - q_N|."""
    sols = [make(n) for n in levels]
    out = {"levels": list(levels), "seconds": [s.seconds for s in sols],
           "newton_iterations": [s.newton_iterations for s in sols], "converged": [s.converged for s in sols],
           "dofs": [s.material_stats["dofs"] for s in sols], "quantities": {}}
    for name, f in quantities.items():
        v = [float(f(s)) for s in sols]
        d = [v[k + 1] - v[k] for k in range(len(v) - 1)]
        entry = {"values": v, "differences": d}
        if len(v) >= 3 and d[-1] != 0 and d[-2] != 0:
            p = math.log2(abs(d[-2]) / abs(d[-1]))
            entry["observed_order"] = p
            pe = min(max(p, 1.0), 8.0)
            rich = v[-1] + d[-1] / (2 ** pe - 1)
            entry["richardson"] = rich
            entry["error_estimate"] = abs(rich - v[-1])
        out["quantities"][name] = entry
    out["solutions"] = sols
    return out


def c1_table_law() -> TableLaw:
    """A table law whose last secant is 1/mu0, so that H(B) is continuously differentiable everywhere (the design
    format's continuation beyond the last point has slope 1/mu0 too). Its solutions are smoother across the saturation
    front than the knee law's, whose dH/dB jumps by mu_r there, and converge more regularly."""
    return TableLaw([0.3, 0.8, 1.2, 1.45, 1.6, 1.7, 2.2],
                    [60.0, 150.0, 400.0, 1500.0, 6000.0, 20000.0, 20000.0 + 0.5 / MU0])


def legacy_table_law() -> TableLaw:
    """The table of the G0 table entry (its last secant is not 1/mu0: dH/dB jumps at the last point)."""
    return TableLaw([0.3, 0.8, 1.2, 1.45, 1.6, 1.7], [60.0, 150.0, 400.0, 1500.0, 6000.0, 20000.0])


def _grid_for(a: float, n: int) -> tuple:
    """Radial element counts that double with n: cavity n/4, shell (thickness 0.2 b) n/2, outer layer n/4; for the
    solid sphere, sphere n/4 and outer layer n/4."""
    return (n // 4, n // 2, n // 4) if a > 0 else (0, n // 4, n // 4)


def convergence_study(quick: bool = False) -> dict:
    """The record: the closed-form checks at their order and the saturating shells' self-convergence (order 2)."""
    rec = {"description": "benchmarks/nonlinear_shell_solver.py convergence study; n is the number of theta elements, "
                          "the radial counts double with it (cavity n/4, shell n/2, outer layer n/4; R = 1.5 b)"}
    knee = KneeLaw(1000.0, 2.0)
    lv = (16, 32, 64) if quick else (16, 32, 64, 128)
    lv_shell = (16, 32, 64) if quick else (16, 32, 64, 128, 256)

    def strip(r):
        r = dict(r)
        r.pop("solutions", None)
        return r

    def errs(q, exact):
        q["exact"] = exact
        q["errors"] = [v - exact for v in q["values"]]
        e = q["errors"]
        q["orders_against_exact"] = [math.log2(abs(e[k]) / abs(e[k + 1])) if e[k + 1] != 0 else None
                                     for k in range(len(e) - 1)]

    mu, a, b = 1000.0, 0.8, 1.0
    # 1. linear shell in a uniform field: B_in / B0 and the dipole reaction against the closed forms, orders 1 and 2
    for p in (1, 2):
        r = refine(lambda n: solve_shell(LinearLaw(mu), a, b, Background.uniform(1.0), n_theta=n, order=p,
                                         n_radial=_grid_for(a, n)), lv,
                   {"B_center_over_B0": lambda s: s.cavity_coefficients(3)[1],
                    "X1": lambda s: s.reaction_ratio(1)})
        errs(r["quantities"]["B_center_over_B0"], linear_shell_shielding(mu, a, b))
        errs(r["quantities"]["X1"], linear_shell_multipole(mu, a, b, 1)["reaction"])
        rec[f"linear_shell_uniform_order{p}"] = strip(r)
    # 2. linear shell in a pure order-2 background: transmission and reaction of that order against the mode solution
    r = refine(lambda n: solve_shell(LinearLaw(mu), a, b, Background({2: 0.5}), n_theta=n, n_radial=_grid_for(a, n)),
               lv, {"T2": lambda s: s.cavity_coefficients(4)[2] / 0.5, "X2": lambda s: s.reaction_ratio(2)})
    ex = linear_shell_multipole(mu, a, b, 2)
    errs(r["quantities"]["T2"], ex["transmission"])
    errs(r["quantities"]["X2"], ex["reaction"])
    rec["linear_shell_order2_background"] = strip(r)
    # 3. the saturating solid sphere (knee mu_r 1000, B_sat 2 T): dipole moment against the ellipsoid closed form
    for B0 in (0.3, 1.0, 3.0):
        st = ellipsoid_axial(knee, 1.0 / 3.0, B0)
        r = refine(lambda n: solve_shell(knee, 0.0, 1.0, Background.uniform(B0), n_theta=n, n_radial=_grid_for(0, n),
                                         thresholds=(2.0,)), lv,
                   {"dipole_A_m2": lambda s: s.dipole_moment_A_m2(), "coenergy_J": lambda s: s.coenergy_J})
        errs(r["quantities"]["dipole_A_m2"], 4.0 * math.pi / 3.0 * st["M_A_per_m"])
        r["B_in_exact_T"] = st["B_T"]
        r["saturated_fraction"] = [s.material_stats["fraction_above_2_T"] for s in r["solutions"]]
        rec[f"solid_sphere_knee_B0_{B0:g}T"] = strip(r)
    # 4. saturating shells (a/b = 0.8): self-convergence in a uniform and in a gradient background
    cases = {"shell_knee_uniform_0.3T": (knee, Background.uniform(0.3), 2.0),
             "shell_knee_gradient_0.3T_0.6T_per_m": (knee, Background.gradient(0.3, 0.6), 2.0),
             "shell_c1_table_gradient_0.2T_0.4T_per_m": (c1_table_law(), Background.gradient(0.2, 0.4), 1.7),
             "shell_legacy_table_gradient_0.2T_0.4T_per_m": (legacy_table_law(), Background.gradient(0.2, 0.4), 1.7)}
    for name, (law, bg, thr) in cases.items():
        r = refine(lambda n: solve_shell(law, a, b, bg, n_theta=n, n_radial=_grid_for(a, n), thresholds=(thr,)),
                   lv_shell,
                   {"gamma1_T": lambda s: s.cavity_coefficients(4)[1],
                    "gamma2_T_per_m": lambda s: s.cavity_coefficients(4)[2],
                    "dipole_A_m2": lambda s: s.dipole_moment_A_m2(),
                    "coenergy_J": lambda s: s.coenergy_J})
        r["saturated_fraction"] = [s.material_stats[f"fraction_above_{thr:g}_T"] for s in r["solutions"]]
        r["B_max_T"] = [s.material_stats["B_max_T"] for s in r["solutions"]]
        r["relative_residual"] = [s.relative_residual for s in r["solutions"]]
        rec[name] = strip(r)
    # 5. the exterior radius and the number of exterior orders, at one grid
    base = dict(n_theta=64, n_radial=_grid_for(a, 64))
    bg = Background.gradient(0.3, 0.6)
    var = {}
    for label, kw in (("R=1.5b,L=80", {}), ("R=1.25b", {"outer": 1.25, "n_radial": (16, 32, 8)}),
                      ("R=2b", {"outer": 2.0, "n_radial": (16, 32, 32)}), ("L=40", {"dtn_order": 40}),
                      ("L=128", {"dtn_order": 128})):
        s = solve_shell(knee, a, b, bg, **{**base, **kw})
        var[label] = {"gamma1_T": s.cavity_coefficients(4)[1], "dipole_A_m2": s.dipole_moment_A_m2(),
                      "converged": s.converged}
    rec["exterior_radius_and_order"] = var
    return rec


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(Path(__file__).parent / "records" / "nonlinear_shell_solver.json"))
    args = ap.parse_args()
    t0 = time.time()
    rec = convergence_study(args.quick)
    rec["total_seconds"] = time.time() - t0
    Path(args.out).write_text(json.dumps(rec, indent=1, default=float) + "\n")
    print(json.dumps(rec, indent=1, default=float))
