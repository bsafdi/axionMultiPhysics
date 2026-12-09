# Robustness of the AMS-preconditioned 3D solves

With a gauge mass scaled with the whole mesh, the static and pickup 3D solves stall or break down next to thin
features, slits and superconducting bodies, and at ND3: the toroid at ND2 with a 1.5° slit hits the 800-iteration cap
in all three solves, the ND3 toroid pickup solve stops at a relative residual of 0.38, CORE at ND2 runs for hours,
and typical counts are 160–370 per ND2 solve.

The cause is the gauge regularization of the curl-curl operator, not AMS. With it scaled per element (the default),
every one of those cases converges to a relative residual of 1e-10 or below: the toroid with a 1.5° slit at ND2 in
200 instead of 2400 capped iterations (9× less solver time), the same design at ND3 in 570 instead of 2400
(3× less), and CORE with iron at ND2, which breaks down after a few iterations with the global gauge mass, in ~150 per
solve. The per-element scaling also avoids a failure on the full-wave diagnostic designs (a solenoid with a coax
pickup inside a large infinity shell), where the global gauge mass gives a static field of pure noise.

This page records the cause, the remedy, and the measurements of both formulations.

- Benchmark: `benchmarks/ams_robustness.py` (cases and solver variants).
- Record: `benchmarks/records/ams_robustness.json`.
- Variant `m2` is the global-gauge formulation with hypre's AMS defaults (iteration counts 42 + 43 + 89 on the ND1
  toroid case), selectable in the same build, so both columns come from one build.

## The cause: the gauge mass was scaled with the whole mesh, not with the element

`curl(ν curl ·)` is singular on gradients, so the assembled operator carries a mass term `ε |u|²`. With a global
gauge mass, `ε = 10⁻⁸ ν₀/L²` with `L` the size of the whole mesh *including the infinity shell*. In an element
of size `h_e` the curl-curl entries scale like `ν_e h_e` and the mass entries like `ε h_e³`, so the gauge
term is a relative perturbation

    κ_eff(e) = ε h_e² / ν_e = 10⁻⁸ (h_e/L)²  (global gauge)

of the local stiffness. With a device of 1 m, a shell of `L ≈ 10 m` and slit elements of `h_e ~ 10⁻³ m`,
κ_eff ~ 10⁻²² — far below double-precision round-off. The gauge term is then *lost* when the matrix is
assembled: AMS's gradient-space (β-Poisson) matrix `Gᵗ A G = ε Gᵗ M G` is numerically singular, its AMG
solve returns garbage, and PCG either stalls or breaks down (`(Br, r) < 0`, `(Ad, d) < 0`).

The `(h_e/L)²` is directly visible in the `solenoid_coax_nd2_R*` cases below, which are the same design
meshed inside a larger and larger infinity shell: with the global ε the static solve stalls at a
relative residual of 0.25 at `domain_radius` = 3 m and at 16 at 4.5 m (a 73 % error in Ψ and a factor 5 in W,
i.e. a static field that is essentially noise), purely because `L` grew. With the per-element ε both
converge to 1e-10.

The remedy is to scale the gauge mass per element,

    ε_e = κ ν_e / h_e²   with h_e the smallest element width,

so that κ_eff = κ *everywhere*, independent of the mesh, the device size and the shell radius. In the
infinity shell `ν_e` is the element mean of the trace/3 of the mapped tensor (which vanishes tangentially
at the outer radius); in iron it is `ν₀`, the largest value `ν(|B|)` can take as it saturates.

### Calibrating κ

κ is bounded on both sides, and both bounds are measured.

**The upper bound is accuracy.** The error of every reported quantity is linear in κ, as first-order
perturbation theory requires (toroid, 1.5° slit, h = 0.45, ND1, against the exactly gauge-free solve
`singular`, i.e. ε = 0 with AMS's `SetSingularProblem`):

| κ (variant) | PCG iterations | max rel. residual | ΔΨ | ΔL_p | ΔW |
|---|---|---|---|---|---|
| 10⁻¹¹ (`gauge1e-11`) | 104 | 4e-11 | -6.4e-07 | -1.3e-06 | -4.8e-09 |
| 10⁻¹² (`new` at order ≤ 2) | 138 | 6e-11 | -6.4e-08 | -1.3e-07 | -4.7e-10 |
| 10⁻¹³ (`gauge1e-13`) | 142 | 6e-11 | -6.4e-09 | -1.3e-08 | -4.5e-11 |
| 10⁻¹⁴ (`gauge1e-14`) | 102 | 7e-11 | -6.7e-10 | -1.3e-09 | -2.2e-12 |
| 10⁻¹⁵ (`gauge1e-15`) | 8 | 2e+01 — breakdown | — | — | — |
| 0 (`gauge0`) | 24 | 1.0 — breakdown | — | — | — |
| 0 + singular mode (`singular`) | 209 | 2e-11 | reference | | |
| 10⁻⁸ ν₀/L² (`gauge_global`, global gauge) | 104 | 4e-11 | -2.8e-09 | -5.1e-09 | -3.7e-10 |

**The lower bound is a round-off floor, and it rises with everything that makes the element matrices worse
conditioned** — the aspect ratio of the elements and the polynomial order — because the gauge term has to
survive the cancellation `Gᵗ K G = 0` in AMS's β-Poisson matrix. Iterations of the first static solve
(`cap` = stopped at the 800-iteration cap, `breakdown` = PCG quit within a few iterations, both reported as
"results are NOT reliable"):

| case | `m2` (global gauge) | 10⁻¹⁴ | 10⁻¹³ | 10⁻¹² | 10⁻¹¹ |
|---|---|---|---|---|---|
| toroid ND1, 1.5° slit | 42 | 31 | 32 | **32** | 32 |
| toroid ND2, 1.5° slit | cap (4.7e-4) | cap (1.9e+02) | 56 | **57** | 57 |
| CORE ND2, iron, coarse surface mesh | breakdown (5 its) | — | 777 ᵃ | **139** | 138 |
| toroid ND3, 3° slit | cap (0.19) | — | cap (1.1) | breakdown (24 its) | **140** |

(bold = the default for that order; ᵃ from an earlier run of the same design and mesh, not in the current
record. The `m2` column is the global gauge mass *and* hypre's AMS defaults.)

The default is therefore **κ = 10⁻¹² at order ≤ 2 and κ = 10⁻¹¹ at order ≥ 3**: three decades above the
floor in the validated (ND1/ND2) regime, where it costs 6e-8 of Ψ — four orders below the 3D-vs-2D
discretization differences that regime is quoted at — and the larger value at order 3, which is the only
one that converges there (10⁻¹² breaks down, 10⁻¹³ stalls). `AXMP_GAUGE` overrides it, and
`tests/test_3d.py` compares the default against the gauge-free solve and fails if the perturbation grows
past 2e-8.

## Other changes

- **AMS/AMG options** (`HYPRE_AMSSetAlphaAMGOptions`/`BetaAMGOptions`): strength threshold θ = 0.5 (hypre's
  default is 0.25, θ = 0.5 is the usual 3D value) and no aggressive coarsening (MFEM's default is one
  level). On the ND2 slit case the two together save a quarter of the iterations (263 → 199 at the same
  gauge mass); on the ND1 case they interact non-monotonically with the pickup solve (see below), which is
  why the choice follows the larger cases.
- **The operator and the AMS setup are reused** between solves that share them: the lift solves of
  `solve_with_bodies`, the extra lift solves of each Newton step, and the pickup solves. The same holds for
  the right-hand-side-independent part of the divergence cleaning (the H1 operator `Gᵗ M G`, its BoomerAMG
  setup, the body-gradient modes and their Gram matrix). At the same iteration count this takes the solver
  time of the ND1 case below from 13.0 s to 9.7 s (`m2` vs `m2_plus_reuse`), i.e. a quarter of the cost of a
  three-solve phase; the saving grows with the number of solves (five for CORE with iron, 1 + n per Newton
  step).
- **The preconditioner is applied on the free DOFs only** (`FreeDofSolver`). Eliminated essential DOFs are
  decoupled rows whose residual is zero throughout the iteration; a correction placed there by AMS only
  adds a badly scaled component to the Krylov space. The measured effect is neutral on the cases below,
  but it keeps the body DOFs exactly at their lift values.
- **PCG comes from MFEM** (`mfem::CGSolver`) instead of `HyprePCG`, because hypre's PCG only accepts a
  `HypreSolver` as preconditioner. The iteration counts are identical where both apply (36 vs 36 on a
  superconducting ring, 174 vs 174 on the ND1 toroid case).

## Both formulations, case by case

Generated by `python benchmarks/ams_robustness.py collect runs/ams`; `m2` (the record's name) is the global-gauge
formulation, `new` the default (local) one, and the Ψ/L_p/W columns are relative to `new` (a case whose solve stalled is marked, and
its results are meaningless). "solver" is the time of the assembly, the AMS setup, the cleaning and the
iterations of all solves; "total" includes meshing and post-processing.

<!-- TABLE -->

### toroid_slit1.5_nd1_h0.45 (71,494 DOFs, 1 MPI ranks)

| variant | PCG iterations (per solve) | max rel. residual | solver [s] | total [s] | peak RSS/rank [GB] | Psi rel. to `new` | L_p rel. | W rel. |
|---|---|---|---|---|---|---|---|---|
| `m2` | 174 (42 + 43 + 89) | 2.5e-11 | 13 | 39 | 0.2 | +6.1e-08 | +1.2e-07 | +1.0e-10 |
| `new` | 138 (32 + 32 + 74) | 5.6e-11 | 10 | 36 | 0.2 | +0.0e+00 | +0.0e+00 | +0.0e+00 |
| `m2_plus_reuse` | 174 (42 + 43 + 89) | 2.5e-11 | 10 | 36 | 0.2 | +6.1e-08 | +1.2e-07 | +1.0e-10 |
| `gauge_global` | 104 (32 + 32 + 40) | 4.0e-11 | 8 | 34 | 0.2 | +6.1e-08 | +1.2e-07 | +1.1e-10 |
| `gauge1e-11` | 104 (32 + 32 + 40) | 4.1e-11 | 8 | 34 | 0.2 | -5.8e-07 | -1.1e-06 | -4.3e-09 |
| `gauge1e-12` | 138 (32 + 32 + 74) | 5.6e-11 | 10 | 36 | 0.2 | +0.0e+00 | +0.0e+00 | +0.0e+00 |
| `gauge1e-13` | 142 (32 + 32 + 78) | 5.8e-11 | 10 | 36 | 0.2 | +5.8e-08 | +1.1e-07 | +4.3e-10 |
| `gauge1e-14` | 102 (31 + 32 + 39) | 6.8e-11 | 8 | 34 | 0.2 | +6.3e-08 | +1.3e-07 | +4.7e-10 |
| `gauge1e-15` | 8 (2 + 4 + 2) **stall** | 2.2e+01 | 2 | 29 | 0.2 | -3.0e-01 | -2.9e-01 | -4.0e-02 |
| `gauge0` | 24 (2 + 21 + 1) **stall** | 1.0e+00 | 3 | 29 | 0.2 | -1.0e+00 | -1.0e+00 | -1.0e+00 |
| `amg_m2` | 181 (43 + 44 + 94) | 2.5e-11 | 10 | 36 | 0.2 | +1.4e-11 | +7.3e-13 | -6.2e-13 |
| `theta0.25` | 109 (34 + 34 + 41) | 4.4e-11 | 8 | 34 | 0.2 | +6.7e-12 | +2.8e-13 | -1.6e-12 |
| `agg1` | 114 (35 + 35 + 44) | 2.7e-11 | 7 | 33 | 0.2 | -4.2e-12 | +3.7e-13 | -2.7e-12 |
| `sweeps2` | 118 (28 + 27 + 63) | 6.0e-11 | 10 | 36 | 0.2 | +7.4e-12 | +4.0e-13 | -2.2e-12 |
| `sweeps3` | 109 (26 + 25 + 58) | 3.9e-11 | 10 | 36 | 0.2 | +2.3e-12 | -2.8e-13 | -2.3e-12 |
| `chebyshev` | 168 (37 + 39 + 92) | 5.0e-11 | 12 | 38 | 0.2 | -1.8e-12 | +3.6e-13 | -6.3e-12 |
| `maxit3000` | 138 (32 + 32 + 74) | 5.6e-11 | 10 | 36 | 0.2 | +0.0e+00 | +0.0e+00 | +0.0e+00 |
| `singular` | 209 (64 + 66 + 79) | 2.1e-11 | 11 | 37 | 0.2 | +6.4e-08 | +1.3e-07 | +4.7e-10 |
| `fgmres` | 141 (32 + 29 + 80) | 5.7e-09 | 10 | 36 | 0.3 | +2.4e-10 | +8.8e-10 | -2.1e-10 |
| `no_proj` | 138 (32 + 32 + 74) | 5.6e-11 | 10 | 36 | 0.2 | +0.0e+00 | +0.0e+00 | +0.0e+00 |

### toroid_slit3_nd2_h0.45 (377,452 DOFs, 8 MPI ranks)

| variant | PCG iterations (per solve) | max rel. residual | solver [s] | total [s] | peak RSS/rank [GB] | Psi rel. to `new` | L_p rel. | W rel. |
|---|---|---|---|---|---|---|---|---|
| `m2` | 248 (72 + 78 + 98) | 4.9e-11 | 24 | 59 | 0.7 | +4.7e-09 | +9.4e-09 | +7.2e-11 |
| `new` | 193 (55 + 59 + 79) | 7.9e-11 | 18 | 51 | 0.7 | +0.0e+00 | +0.0e+00 | +0.0e+00 |

### toroid_slit1.5_nd2_h0.45 (382,132 DOFs, 8 MPI ranks)

| variant | PCG iterations (per solve) | max rel. residual | solver [s] | total [s] | peak RSS/rank [GB] | Psi rel. to `new` | L_p rel. | W rel. |
|---|---|---|---|---|---|---|---|---|
| `m2` | 2400 (800 + 800 + 800) **stall** | 4.7e-04 | 216 | 273 | 0.7 | -1.6e-04 | +1.9e-05 | +7.5e-05 |
| `new` | 199 (57 + 61 + 81) | 8.5e-11 | 24 | 80 | 0.7 | +0.0e+00 | +0.0e+00 | +0.0e+00 |
| `m2_plus_reuse` | 2400 (800 + 800 + 800) **stall** | 4.7e-04 | 207 | 263 | 0.7 | -1.6e-04 | +1.9e-05 | +7.5e-05 |
| `gauge_global` | 2400 (800 + 800 + 800) **stall** | 7.5e-02 | 244 | 300 | 0.7 | +6.3e-05 | -7.5e-06 | +9.4e-06 |
| `gauge1e-11` | 199 (57 + 61 + 81) | 1.0e-10 | 24 | 81 | 0.7 | -3.5e-07 | -7.0e-07 | -3.4e-09 |
| `gauge1e-13` | 200 (56 + 61 + 83) | 9.1e-11 | 24 | 81 | 0.7 | +3.5e-08 | +7.0e-08 | +3.4e-10 |
| `gauge1e-14` | 2400 (800 + 800 + 800) **stall** | 1.9e+02 | 246 | 302 | 0.7 | +7.0e-01 | +2.2e+01 | +4.8e-03 |
| `amg_m2` | 263 (77 + 78 + 108) | 7.7e-11 | 26 | 83 | 0.7 | +2.7e-11 | -3.3e-12 | -1.0e-12 |
| `theta0.25` | 211 (59 + 66 + 86) | 7.9e-11 | 24 | 81 | 0.7 | +1.7e-11 | -3.1e-12 | +1.4e-12 |
| `agg1` | 222 (62 + 66 + 94) | 8.6e-11 | 23 | 79 | 0.7 | -9.5e-12 | -1.4e-12 | +2.7e-12 |
| `sweeps2` | 186 (53 + 58 + 75) | 8.9e-11 | 26 | 83 | 0.7 | +1.9e-11 | -1.8e-12 | -6.8e-13 |
| `singular` | 1063 (132 + 131 + 800) **stall** | 1.4e-04 | 87 | 143 | 0.7 | +4.0e-08 | +7.2e-08 | +3.7e-10 |
| `fgmres` | 204 (58 + 55 + 91) | 5.7e-11 | 25 | 82 | 0.7 | +3.0e-10 | +2.8e-12 | -1.2e-10 |
| `no_proj` | 199 (57 + 61 + 81) | 8.5e-11 | 24 | 81 | 0.7 | +0.0e+00 | +0.0e+00 | +0.0e+00 |

### toroid_slit3_nd3_h0.45 (1,095,702 DOFs, 8 MPI ranks)

| variant | PCG iterations (per solve) | max rel. residual | solver [s] | total [s] | peak RSS/rank [GB] | Psi rel. to `new` | L_p rel. | W rel. |
|---|---|---|---|---|---|---|---|---|
| `m2` | 2400 (800 + 800 + 800) **stall** | 6.8e+02 | 902 | 977 | 1.6 | +5.6e-01 | +4.7e+02 | +1.6e+02 |
| `new` | 570 (140 + 167 + 263) | 1.9e-10 | 260 | 328 | 1.5 | +0.0e+00 | +0.0e+00 | +0.0e+00 |
| `gauge1e-12` | 69 (24 + 23 + 22) **stall** | 9.4e-03 | 45 | 111 | 1.5 | -6.4e-05 | -1.1e-05 | -5.9e-07 |
| `gauge1e-13` | 2400 (800 + 800 + 800) **stall** | 1.1e+00 | 1055 | 1123 | 1.5 | +3.8e-04 | +3.0e-03 | -1.4e-05 |
| `maxit3000` | 570 (140 + 167 + 263) | 1.9e-10 | 259 | 326 | 1.5 | +0.0e+00 | +0.0e+00 | +0.0e+00 |

### toroid_ideal_nd3_h0.45 (1,074,561 DOFs, 8 MPI ranks)

| variant | PCG iterations (per solve) | max rel. residual | solver [s] | total [s] | peak RSS/rank [GB] | Psi rel. to `new` | L_p rel. | W rel. |
|---|---|---|---|---|---|---|---|---|
| `m2` | 2067 (74 + 800 + 393 + 0 + 800) **stall** | 1.6e-10 | 917 | 1004 | 1.5 | +1.7e-08 | +2.8e-08 | +3.3e-09 |
| `new` | 358 (35 + 109 + 105 + 0 + 109) | 1.1e-09 | 191 | 270 | 1.4 | +0.0e+00 | +0.0e+00 | +0.0e+00 |

### core_iron_nd2_h0.5_coarse_surface (1,475,106 DOFs, 8 MPI ranks)

| variant | PCG iterations (per solve) | max rel. residual | solver [s] | total [s] | peak RSS/rank [GB] | Psi rel. to `new` | L_p rel. | W rel. |
|---|---|---|---|---|---|---|---|---|
| `m2` | 51 (5 + 13 + 23 + 3 + 7) **stall** | 1.3e+01 | 62 | 343 | 3.0 | -1.0e+00 | -1.0e+00 | -8.8e-01 |
| `new` | 4771 (139 + 155 + ... + 171, 31 solves) | 5.0e-08 | 1873 | 2273 | 3.0 | +0.0e+00 | +0.0e+00 | +0.0e+00 |
| `gauge1e-11` | 4766 (138 + 154 + ... + 171, 31 solves) | 5.2e-09 | 2087 | 2522 | 3.0 | -2.0e-06 | -3.4e-06 | -5.3e-07 |

### solenoid_coax_nd2_R3 (967,144 DOFs, 8 MPI ranks)

| variant | PCG iterations (per solve) | max rel. residual | solver [s] | total [s] | peak RSS/rank [GB] | Psi rel. to `new` | L_p rel. | W rel. |
|---|---|---|---|---|---|---|---|---|
| `m2` | 901 (800 + 101) **stall** | 2.5e-01 | 205 | 431 | 2.3 | +3.1e-03 | +3.0e-10 | +6.7e-03 |
| `new` | 225 (81 + 144) | 1.1e-10 | 71 | 291 | 2.3 | +0.0e+00 | +0.0e+00 | +0.0e+00 |
| `gauge1e-13` | 162 (79 + 83) | 9.3e-11 | 56 | 277 | 2.3 | +6.5e-10 | +8.6e-10 | +3.1e-10 |

### solenoid_coax_nd2_R4.5 (1,303,798 DOFs, 8 MPI ranks)

| variant | PCG iterations (per solve) | max rel. residual | solver [s] | total [s] | peak RSS/rank [GB] | Psi rel. to `new` | L_p rel. | W rel. |
|---|---|---|---|---|---|---|---|---|
| `m2` | 1600 (800 + 800) **stall** | 1.6e+01 | 452 | 702 | 3.1 | +7.3e-01 | +6.6e-10 | +4.2e+00 |
| `new` | 347 (116 + 231) | 1.4e-10 | 138 | 383 | 3.1 | +0.0e+00 | +0.0e+00 | +0.0e+00 |
| `gauge1e-13` | 568 (127 + 441) | 9.9e-11 | 209 | 449 | 3.1 | +6.4e-10 | +8.6e-10 | +3.2e-10 |

### sc_sphere_h0.12 (193,678 DOFs, 4 MPI ranks)

| variant | PCG iterations (per solve) | max rel. residual | solver [s] | total [s] | peak RSS/rank [GB] | Psi rel. to `new` | L_p rel. | W rel. |
|---|---|---|---|---|---|---|---|---|
| `m2` | 79 (79) | 6.8e-12 | 8 | 22 | 0.5 | - | - | +1.2e-15 |
| `new` | 67 (67) | 6.6e-12 | 8 | 21 | 0.5 | - | - | +0.0e+00 |
| `gauge_global` | 67 (67) | 6.6e-12 | 7 | 21 | 0.5 | - | - | +8.8e-16 |
| `amg_m2` | 79 (79) | 6.9e-12 | 7 | 21 | 0.5 | - | - | -2.9e-16 |

### sc_sphere_h0.08 (315,584 DOFs, 8 MPI ranks)

| variant | PCG iterations (per solve) | max rel. residual | solver [s] | total [s] | peak RSS/rank [GB] | Psi rel. to `new` | L_p rel. | W rel. |
|---|---|---|---|---|---|---|---|---|
| `m2` | 81 (81) | 7.6e-12 | 8 | 40 | 0.6 | - | - | +3.5e-15 |
| `new` | 70 (70) | 6.3e-12 | 8 | 31 | 0.6 | - | - | +0.0e+00 |
<!-- /TABLE -->

The pickup solve is consistently the hardest of the three (81 of the 199 iterations of the ND2 slit case),
and its count is sensitive at the factor-of-two level to changes of the operator far below the
discretization error (39 at κ = 10⁻¹⁴ against 78 at 10⁻¹³ on the ND1 case, with the same residual reached):
that solve runs close to the stagnation regime of PCG, so its iteration count should not be read as a smooth
function of the settings.

## What did not work

- **`mfem::LORSolver<mfem::HypreAMS>` (low-order-refined AMS) is not usable on our meshes.** MFEM 4.10's
  `LORBase::ConstructLocalDofPermutation` casts every element to `TensorBasisElement` (quadrilaterals and
  hexahedra) with an `MFEM_ASSERT`, which is compiled out in a release build; on a tetrahedral ND space it
  dereferences a null pointer and the solve segfaults. The meshes produced by `axmp-mesher` are
  tetrahedral, so neither `LORSolver` nor `ParLORDiscretization` can be used, with or without the
  (GaussLobatto, IntegratedGLL) basis pair, until MFEM supports simplices there. (The basis pair itself
  has no effect on tetrahedra: `ND_TetrahedronElement` carries a fixed basis.)
- **A two-level p-multigrid V-cycle** (AMS on the nested ND1 space of the same mesh as the coarse solver,
  l1-SSOR or l1-Jacobi on the ND_p operator as the fine-level smoother, `mfem::Multigrid`) — the natural
  substitute for LOR at high order — is far worse than AMS alone: on a superconducting ring at ND2, 800
  iterations at a relative residual of 6e-2 (l1-SSOR) or 1.7e-1 (l1-Jacobi) against 67 iterations at 2e-11.
  A point smoother does not smooth the gradient near-nullspace of H(curl), which is exactly what AMS's own
  Hiptmair smoothing (a correction in the potential space) is for; a usable p-multigrid would need that
  smoother on the fine level, i.e. essentially AMS itself. It is therefore not offered.
- **Preconditioning with a larger gauge mass than the operator** (AMS built from `curl ν curl + ε_pc M`
  with κ_pc ≫ κ, which would be well conditioned by construction) is much worse: 36 iterations with
  κ_pc = κ against 304 with κ_pc = 10⁻⁶ on a small superconducting ring at ND1 (a case outside the
  benchmark, measured with the global gauge). The gradient components the preconditioner then
  mis-scales by κ_pc/κ are excited by round-off and converge at that rate.
- **Rescaling the diagonal of the eliminated (essential) rows** to the mean free diagonal — the unit
  diagonal left by `EliminateRowsCols` is 4–6 orders below the curl-curl diagonal — makes PCG *slower*
  (36 → 78 iterations on the same ring case): those decoupled rows contribute negligibly to the residual as
  long as their diagonal is small, and rescaling them makes the preconditioner's pollution of them visible.
- **AMS's singular mode** (`SetSingularProblem`, with ε = 0, which is the only consistent way to use it)
  works and is exactly gauge-free, but it is slower where it works (209 against 138 iterations on the ND1
  toroid case) and it stalls where it matters: on the ND2 slit case its first two solves converge in 132
  and 131 iterations and the pickup solve runs into the cap at 1.4e-4. It is kept as `AXMP_AMS_SINGULAR=1`
  with `AXMP_GAUGE=0` and is the reference the gauge perturbation is measured against.
- **FGMRES** instead of PCG is as good as PCG but not better (141 against 138 iterations on the ND1 case,
  204 against 199 on the ND2 slit case) and costs 50 stored vectors; `AXMP_SOLVER_FGMRES=1` keeps it
  available. Two or three AMS smoother sweeps buy a few per cent of the iterations (186 against 199 at ND2
  with two sweeps) and lose it again in time per iteration; Chebyshev smoothing is worse (168 against 138 at
  ND1).
- **AMS cycle types outside the 10–14 family crash.** MFEM builds AMS's interpolation matrices for the
  cycle type it was constructed with (13), and the types 1–8 need a single Π block instead of Π_x, Π_y, Π_z:
  `HYPRE_AMSSetCycleType(1)` segfaulted on all 8 ranks of the ND2 slit case (it survived on one rank, 125
  iterations). The knob refuses anything outside 10–14. Within the family, 11 and 14 change the counts
  by ±20 % without a consistent winner, as do two or three smoother sweeps.

## Environment knobs

All of them are solver options: within the solver tolerance the results must not depend on them
(`SolverOpts` in `cpp/src/model3d.cpp`, recorded in `results.json` under `solver.options`).

| variable | default | meaning |
|---|---|---|
| `AXMP_GAUGE` | 1e-12, or 1e-11 at order ≥ 3 | κ of the gauge mass `ε_e = κ ν_e/h_e²` |
| `AXMP_GAUGE_GLOBAL` | 0 | 1: one `ε = κ ν₀/L²` for the whole mesh (the `m2` formulation, with κ = 1e-8) |
| `AXMP_GAUGE_HVOL` | 0 | 1: `h_e = |element|^(1/3)` instead of the smallest element width |
| `AXMP_AMS_THETA` | 0.5 | AMG strength threshold inside AMS |
| `AXMP_AMS_AGG` | 0 | aggressive-coarsening levels inside AMS |
| `AXMP_AMS_CYCLE` | 13 | AMS cycle type (10–14 only; see below) |
| `AXMP_AMS_RLX` / `AXMP_AMS_SWEEPS` | 2 / 1 | AMS smoother type and sweeps |
| `AXMP_AMS_SINGULAR` | 0 | 1: AMS singular mode (use with `AXMP_GAUGE=0`) |
| `AXMP_AMS_ESS_PROJ` | 1 | 0: let the preconditioner act on the essential DOFs too |
| `AXMP_SOLVER_REUSE` | 1 | 0: reassemble the operator, AMS and the cleaning for every solve |
| `AXMP_SOLVER_FGMRES` | 0 | 1: FGMRES instead of PCG |
| `AXMP_SOLVER_TOL` / `AXMP_SOLVER_MAXIT` | 1e-11 / 800 | Krylov tolerance and iteration cap |
| `AXMP_SOLVER_PRINT` | 0 | Krylov/AMS print level |

Note for SLURM: where a site sets `SLURM_EXPORT_ENV=NONE`, `srun` does **not** pass these variables to the ranks
unless the script exports `SLURM_EXPORT_ENV=ALL` or uses `srun --export=ALL`.
`benchmarks/ams_robustness.py collect` checks `solver.options` against the variant it asked for and prints
a warning if a variant did not reach the solver.

## Remaining limitations

- **ND3 is solvable, but not validated.** At κ = 10⁻¹¹ the ND3 toroid case converges
  (140 + 167 + 263 iterations, 331 s, residuals ≤ 1.9e-10, against three capped solves and 972 s with `m2`),
  but there is no h/p convergence study of Ψ, L_p and W at order 3 and the gauge bias there is 6e-7 instead
  of 6e-8, so `mesh.order >= 3` keeps its warning and order 2 stays the production choice. A p-convergence
  study should set `AXMP_GAUGE` explicitly, so that every order carries the same bias.
- **κ is calibrated, not derived.** It is a round-off floor, so a mesh with worse elements, a much larger
  device-to-shell ratio or a higher order can still fall below it. The failure is loud (the true-residual
  check fires and the warning names the knob), but the solver does not adapt by itself. Estimating the floor
  from the assembled matrices (comparing |Gᵗ K G| with ε |Gᵗ M G|) would remove the calibration; it was not
  attempted.
- **A larger infinity shell does not cost robustness, but it costs iterations.** The
  `solenoid_coax_nd2_R*` cases need 225 and 347 iterations at `domain_radius` 3 m and 4.5 m: the shell's
  mapped tensor becomes more anisotropic as it stretches further, which AMS feels. The global-gauge failure on
  these two designs is pure gauge round-off, not the shell itself.
- **A mesh that does not resolve its thin features stays expensive.** The CORE case's surface mesh is 17×
  coarser than the 10 mm walls and the 10 mm neck gap it has to resolve. That is what makes its round-off
  floor so high (κ = 10⁻¹³ still needs 777 iterations for the first solve where 10⁻¹² needs 139), and
  `surface_size` is the real fix there.
- **One CORE solve stops short of the requested tolerance.** The Krylov tolerance is a reduction of the
  *preconditioned* residual; on the CORE case one of the 31 solves stopped at a true relative residual of
  5.0e-8 with 1e-11 requested (the preconditioned norm underestimates the true one there). It is far inside
  the 1e-6 reliability check and the per-solve residuals are in `results.json`, but a case that needs more
  should lower `AXMP_SOLVER_TOL`.
- **CORE at ND2 was not re-measured on one rank.** The global-gauge solver breaks down on it at 1 rank exactly as
  at 8 (2–9 iterations per solve at residuals 0.04–2.9), so the breakdown is not an MPI artefact; the 1-rank
  run of the per-element-gauge solver (31 solves of ~150 iterations on 1.5 M DOFs) is not in the record because of
  its cost. `core_iron_nd2_h0.5_coarse_surface_np1` in the benchmark runs it.
- **The superconducting-sphere case is small.** The design here has 0.3 M DOFs and converges with both
  formulations (81 → 71 iterations); a 6.5 M-DOF sphere at h = 0.08, where a stall was seen, is not in the
  repository.
- **Memory is unchanged** by the new settings (0.7 GB/rank at 0.38 M DOFs, 3.0 GB/rank at 1.48 M DOFs, the
  same for `m2` and `new`): switching off aggressive coarsening costs no measurable memory at these sizes.
- **The 3D full-wave solver's preconditioner is untouched.** `model3d_fullwave.cpp` builds AMS on the SPD
  magnitude operator with hypre's defaults (θ = 0.25, one level of aggressive coarsening) and its own PML
  mass term; the same θ and coarsening settings may help there, but they have not been tested on it.

## Nonlinear static solves

A 3D design with a nonlinear magnetic law solves its static field by Newton's method, and every Newton step is a
linear solve of the tangent system with AMS-preconditioned Krylov iterations. `solver.static.linear` (see
`docs/design_format.md`) offers four options for those solves: inexact Newton (an Eisenstat-Walker tolerance),
lagging (keeping the AMS hierarchy over several steps), AMS built on the isotropic secant operator instead of the
tangent, and FGMRES instead of PCG. They change the cost, and the solution only within the accuracy of the Newton
stopping test (below: the distance of each to a tightly converged solution). This section measures them.

- Benchmark: `benchmarks/newton_cost_3d.py` (15 generic cases, 13 configurations, 150 cells).
- Record: `benchmarks/records/newton_cost_3d.json`.
- Designs: a spherical shell (radius 0.15 m, thickness 0.015 m) of a soft material in a uniform field, below, at and
  far beyond its knee (the linear shell's largest wall field 0.3, 1.5 and 5 times the saturation), with a sharp knee
  law (`bh: "knee"`) and a smooth one (a tabulated Fröhlich-Kennelly curve), initial μ_r 1e2 to 5e4, on an order-2
  mesh of 330 502 DOFs (the sharp knee at μ_r 5e4 at and beyond its knee on an order-1 mesh of 61 737 DOFs, and its
  first 10 Newton steps on the order-2 mesh); a soft core in a solenoid winding without a background (371 628 DOFs);
  a superconducting ring with a prescribed net current next to saturating iron (one lift solve per Newton step).
  Every cell starts from `initial_guess: "linear"`, the linear solve of the same design, with the gauge refresh off.
- Configurations: `base` (the fixed tolerance, AMS on the tangent, PCG: the reference of the cost comparisons; its
  cells were measured without the `linear` key, which solves the same iterates), the preconditioner options at the
  fixed tolerance (`secant_pcg`, `tangent_fgmres`, `secant_fgmres`), the cost options with AMS on the tangent and PCG
  (`ew`, `lag3`, `ew_lag3`), `tight` (the fixed tolerance to a relative residual of 1e-13: the reference of the
  accuracy comparison), and `linear_twin`, the design with its law replaced by the initial permeability: one
  linear solve, the unit of cost.
- Machine: Lawrencium lr7 (Xeon Gold 6330), 8 MPI ranks unless stated, one thread each, two cells side by side in a
  16-core job (times carry the noise of a shared node: up to 20 %, below). The cells measured again after the review
  of these options (`tight`, every lagging cell with inexact Newton, the capped case's `ew`, every cell of the ring)
  and the forcing sweep ran on lr8 (AMD EPYC), which the tables name: a time ratio is taken only between cells of one
  machine, so those cells' cost is given in the run's own linear solves (in parentheses) and compared through it and
  through the Krylov counts.

### What the study shows

- **Inexact Newton is the option that pays.** With `tolerance: "eisenstat_walker"` the Newton stages take a median
  0.16 of the reference's Krylov iterations (0.04 to 0.90 over the 13 cases with Newton steps; 0.27 counting every
  solve of the run, the initial guess and the background checks included) and the static phase about 0.59 of its time
  (median; 0.16 to 0.99). The gain is largest where the steps are expensive: the sharp knee at μ_r 5e4 runs in 18.6
  instead of 117 linear solves at its knee and 13.6 instead of 79 beyond it, the smooth law beyond its knee in 13.8
  instead of 36. It is small for the superconducting ring next to iron (5.1 against 5.7 linear solves, on lr8), whose
  three steps are cheap and whose lift solves stay at the fixed tolerance.
- **Every option reaches the tightly converged solution within the stopping test's own accuracy.** Against `tight`
  (the fixed tolerance to a relative residual of 1e-13: 4e-15 to 4e-14 on 13 cases; the ring's line search stops at the
  merit's round-off floor, 2e-13), the inexact runs (`ew`) are within 6e-9 of the largest field at the sample points
  (2e-8 of the local field: the smooth law at μ_r 5e4 at its knee) and the fixed-tolerance runs (`base`) within 1.3e-7
  (3.6e-7 of the local field: the smooth law beyond its knee, in the unsaturated wall at the pole, where `base` stopped
  at 9.3e-13). An earlier version of this page gave that 1.3e-7 as the difference made by inexact Newton; it is the
  fixed-tolerance run's own convergence error (one more exact step moves the field there by 3.8e-7, the `tight` run's
  `last_step_field_change`), and the inexact run of the same design is 80 times closer. The residual test bounds the
  field in unsaturated high-permeability iron only to about μ_r times the relative residual (measured: 8 μ_r
  for `base` there): neither iteration is guaranteed better than that, and on these designs the inexact one was the
  closer (table "Distance to a tightly converged solution").
- **The forcing term must be capped: 1e-2, on a plateau from 1e-3 to 3e-2.** With Eisenstat and Walker's η_max = 0.9
  (first term 0.5) the step solves at a sharp knee stop after one PCG iteration, a preconditioned steepest-descent
  step: the merit, not the residual, is what the line search decreases, so the residual rises or stalls there, choice 2
  stays at η_max and its fast-fall safeguard holds 0.729; descent holds and the merit falls at every step, but the
  rate collapses. The shell at μ_r 5e4 at its knee then does not converge within the sweep's 8 minutes with 0.9 or
  0.1 (before the review: 641 Newton steps over 19 continuation stages with 0.9), while from 3e-2 down to 1e-3 it
  converges in 30 to 48 steps, about the exact iteration's 57 (the step count at a sharp knee is erratic). Beyond its
  knee the bound on the true linear residual (0.3, below) now rescues 0.9 and 0.1 (46 steps; a time-out with 0.9
  before), and 3e-2 to 1e-3 take 27 to 33. Below 3e-2 the iterations grow (1e-3: twice the Krylov iterations of 1e-2)
  while the steps do not fall, so 1e-2 sits a factor 3 inside the plateau. On the smooth laws and the core every value
  converges at about the same cost (`benchmarks/newton_forcing_3d.py`, record
  `benchmarks/records/newton_forcing_3d.json`; table below). Under the cap the forcing term is 1e-2 until a step
  reduces the residual more than about tenfold, then 0.9 (r_k/r_{k-1})^2, raised by Kelley's floor near the target;
  the fast-fall safeguard never acts. The cap was measured for μ_r up to 5e4, on these meshes.
- **The true linear residual.** The forcing term bounds PCG's preconditioned residual; the true relative residual
  \|K d + F\| / \|F\| of a step measured up to 17 times larger (36 at η_max 1e-3). A step whose true residual is above
  0.3 is solved again tenfold tighter (`residual_retries`): at the cap 1e-2 none was needed in the study (the largest
  true residual 0.09); at 0.9 it is what makes the forcing sweep converge beyond the knee.
- **Lagging does not pay reliably; it stays experimental.** At the fixed tolerance (`lag3`) a hierarchy kept across a
  step that moves the saturated set no longer fits the new tangent where the iron crosses its knee: the second step's
  solve on the first step's AMS does not reach its tolerance within the rule's budget (core_knee_knee: 327 iterations
  allowed, then 122 on a new hierarchy), is repeated on a new one, and the stage then builds one for every step. On
  the smooth laws at low μ_r one hierarchy serves every step (1 setup for 6 or 7 steps) at more Krylov iterations.
  Alone, lagging 3 costs a median 1.07 of the reference's time (0.71 at best, the smooth law at μ_r 1e3; 1.26 at worst).
  With inexact Newton (`ew_lag3`, measured again after its reference was corrected: a stage's first step is solved to
  1e-2 in 2 PCG iterations, CG's start-up, and a budget of 3 iterations per decade from it refused hierarchies that a
  fresh one did not beat; the rule's counts are now at least 10 iterations) one hierarchy serves every step on seven
  of the fourteen cases (the smooth laws at their knee up to μ_r 1e4 and below it, the cores' deep and smooth cases,
  the ring), at 1.0 to 1.7 times the Krylov iterations of `ew`; their cost in the run's own linear solves falls by 0 to
  30 % on six of them (smooth law at μ_r 1e2: 5.2 against 7.3) and rises by 11 % on the ring (both measured on lr8),
  at the sharp knee it rises (43 against 35), and elsewhere every step builds. Break-even: keeping a hierarchy pays while a step's iterations stay below (1 + setup/Krylov) times a
  fresh hierarchy's, about 1.2 at the fixed tolerance (setup a tenth of the Newton stages' time, Krylov a half: the
  smooth law at its knee, 10.8 s and 48.9 s of 94 s) and about 2 under inexact Newton (setup a fifth, Krylov a sixth);
  a factor 3 keeps hierarchies that already lose (`shell_smooth_10000_knee/lag3`: reuses at 83 to 160 iterations
  against 71 fresh, 1002 iterations against 556, cost 7.0 against 5.93). Under inexact Newton the setup and the
  tangent's assembly (a quarter) are what remains to save (`ams_setup_seconds`, `krylov_seconds`, `assembly_seconds`
  in the record). Known gaps of the option: only the step's first solve on a kept hierarchy is capped at the budget and
  repeated on a new hierarchy; its lift solves and retries run uncapped (the ring with lagging 100: lifts of 409 to 416
  PCG iterations on the kept hierarchy against 33 fresh), and a failure there ends the stage. Not measured: the default
  scope's FGMRES route through `AXMP_SOLVER_FGMRES` without the key (the key's route is tested).
- **AMS on the secant operator fails at a sharp knee and costs more everywhere.** At a sharp knee the generalized
  eigenvalues of the tangent against the secant span up to μ_r: the second Newton step's PCG does not converge in 800
  iterations (the solve ends `linear_solve_failed`), as the design note expected. On the smooth laws it takes 1.1 to 9
  times the tangent's iterations per step (μ_r 1e2 at its knee: 162 against 73; μ_r 5e4: 598 against 68), a median 1.7
  times the time. It is not recommended.
- **FGMRES changes nothing measurable** around AMS on the tangent (median time ratio 1.01; iterations within a few
  percent), and does not rescue the secant. Under inexact Newton its directions carry no angle bound (a residual-
  minimizing iterate need not be a descent direction, and a negative slope says nothing about how much): inexact
  Newton with FGMRES is covered by these measurements only.
- **Ranks**: the iteration counts per step change by a few percent between 4, 8 and 16 ranks (AMS's coarsening and
  smoother depend on the partition), for every option.
- **The target of 3 to 4 linear solves** is met only with inexact Newton on the smooth laws at their knee and
  μ_r up to 1e4 (3.5 to 3.8 linear twins). Elsewhere a nonlinear solve costs 4.3 to 19 linear solves with inexact
  Newton and 4.6 to 117 without. A design with a background costs about 3 linear solves even with no Newton step (the
  sharp knee below its knee: the guess, the gauge-bias estimate's solve, the background checks), which this target
  cannot absorb.
- **Timing noise.** The cells ran two at a time on shared nodes; the same arithmetic measured twice differed by up to
  20 % in time (the sharp knee beyond its knee: 147 s and 121 s for the same iterations). The Krylov counts, which
  are exact, carry the comparisons where the times are close.
- **What was not measured.** Initial permeabilities above 5e4 (mu-metal-class materials reach 1e5 to 1e6): the
  numerics review ran the sharp-knee shell at its knee with μ_r 1e6 on the 62k-DOF mesh, where the fixed tolerance
  ends `linear_solve_failed` after 38 s (a step solve at the 800-iteration cap) and inexact Newton, with 1e-2 or 1e-3,
  had not converged after 200 s: beyond AMS on the tangent on that mesh, whatever the forcing term, and with inexact
  steps a long non-convergence (now followed by the fallback's fixed-tolerance run) instead of a prompt failure. The
  sharp knee at μ_r 5e4 on the order-2 mesh ran only its first 10 steps (the `_capped` case). Designs with several
  free masters, circuits, and gauge-refresh stages under inexact steps beyond the tests are not in the study.

<!-- newton_forcing_3d:begin -->

Generated by `benchmarks/newton_forcing_3d.py collect --doc` from `benchmarks/records/newton_forcing_3d.json`: the `ew` cell of each case with `solver.static.linear.eta_max` (the largest and the first forcing term), 8 MPI ranks: Newton steps kept, stages, Krylov iterations of every solve of the run (a fallback's included), static time, and whether the inexact run fell back to fixed-tolerance steps, after how many inexact steps (a run is stopped after 8 minutes: timeout).

| case | eta_max 0.9 | eta_max 0.1 | eta_max 0.03 | eta_max 0.01 | eta_max 0.001 |
|---|---|---|---|---|---|
| shell_knee_50000_deep_o1 | 46 steps, 2 stage(s), 1031 Krylov, 31 s | 46 steps, 2 stage(s), 1014 Krylov, 26 s | 33 steps, 1 stage(s), 869 Krylov, 19 s | 27 steps, 1 stage(s), 968 Krylov, 19 s | 29 steps, 1 stage(s), 2560 Krylov, 26 s |
| shell_knee_50000_knee_o1 | timeout | timeout | 47 steps, 2 stage(s), 1315 Krylov, 31 s | 48 steps, 2 stage(s), 1266 Krylov, 28 s | 30 steps, 1 stage(s), 2233 Krylov, 26 s |
| shell_smooth_50000_knee | 10 steps, 1 stage(s), 164 Krylov, 67 s | 10 steps, 1 stage(s), 155 Krylov, 54 s | 10 steps, 1 stage(s), 166 Krylov, 57 s | 9 steps, 1 stage(s), 156 Krylov, 51 s | 10 steps, 1 stage(s), 198 Krylov, 66 s |
| shell_smooth_50000_deep | 14 steps, 1 stage(s), 166 Krylov, 82 s | 14 steps, 1 stage(s), 183 Krylov, 66 s | 17 steps, 1 stage(s), 207 Krylov, 81 s | 16 steps, 1 stage(s), 227 Krylov, 76 s | 17 steps, 1 stage(s), 328 Krylov, 98 s |
| core_knee_knee | 26 steps, 1 stage(s), 188 Krylov, 137 s | 17 steps, 1 stage(s), 171 Krylov, 72 s | 17 steps, 1 stage(s), 198 Krylov, 77 s | 14 steps, 1 stage(s), 190 Krylov, 64 s | 17 steps, 1 stage(s), 315 Krylov, 88 s |

Code revision of the runs: pre-0.3.0 study revision D, pre-0.3.0 study revision E; machine: lr8.

<!-- newton_forcing_3d:end -->

<!-- newton_cost_3d:begin -->

Generated by `benchmarks/newton_cost_3d.py collect` from `benchmarks/records/newton_cost_3d.json` (150 cells). Cost: the static phase's time (`timing.static_s`) over that of the linear twin (the design with the law replaced by its initial permeability), and in parentheses over the initial guess's solves (the same linear problem inside the run); 8 MPI ranks unless stated. Machines: lr7 (105 cells); lr8 (45 cells); a time ratio is taken only between cells of one machine (else '-').

**Preconditioner options** (fixed tolerance, hierarchy rebuilt every step): Newton iterations / Krylov iterations per step (mean / max) / cost in linear solves.

| case | AMS(tangent) PCG | AMS(secant) PCG | AMS(tangent) FGMRES | AMS(secant) FGMRES |
|---|---|---|---|---|
| shell_knee_50000_below | 0 / - / 2.86 (3.13) | 0 / - / 2.84 (2.94) | 0 / - / 2.63 (2.98) | 0 / - / 2.81 (2.94) |
| shell_knee_50000_knee_o1 | 57 / 531 / 788 / 117 (277) | not converged (linear_solve_failed) | 57 / 730 / 800 / 164 (447) | not converged (linear_solve_failed) |
| shell_knee_50000_deep_o1 | 33 / 385 / 603 / 78.9 (134) | not converged (linear_solve_failed) | 33 / 685 / 800 / 102 (220) | not converged (linear_solve_failed) |
| shell_knee_50000_knee_capped | not converged (iteration_cap) | not converged (linear_solve_failed) | not converged (iteration_cap) | not converged (linear_solve_failed) |
| shell_smooth_50000_below | 2 / 76 / 80 / 4.59 (5.55) | 2 / 85 / 89 / 5.16 (5.76) | 2 / 84 / 87 / 4.79 (5.4) | 2 / 93 / 94 / 5.21 (6.37) |
| shell_smooth_50000_knee | 9 / 68 / 74 / 14.5 (12.7) | 9 / 598 / 713 / 44.6 (59.1) | 9 / 72 / 74 / 11.2 (12.9) | timeout |
| shell_smooth_50000_deep | 18 / 90 / 179 / 36.3 (26) | timeout | 18 / 104 / 191 / 31.9 (30) | timeout |
| shell_smooth_100_knee | 6 / 73 / 74 / 6.15 (10.1) | 6 / 162 / 168 / 8.16 (16.3) | 6 / 75 / 76 / 5.45 (9.7) | 6 / 171 / 177 / 8.46 (16.9) |
| shell_smooth_1000_knee | 6 / 71 / 73 / 7.31 (9.89) | 6 / 279 / 292 / 12.3 (22.5) | 6 / 73 / 75 / 5.91 (10.7) | 6 / 314 / 329 / 13.4 (25.3) |
| shell_smooth_10000_knee | 7 / 69 / 72 / 5.93 (10.5) | 7 / 447 / 497 / 16.9 (36.1) | 7 / 72 / 74 / 5.97 (12.2) | 7 / 555 / 611 / 20.3 (42.9) |
| shell_knee_1000_knee | 17 / 75 / 86 / 15.4 (23.9) | timeout | 17 / 74 / 85 / 13 (24.4) | timeout |
| core_knee_knee | 14 / 77 / 122 / 14.4 (19.7) | timeout | 14 / 76 / 117 / 14.4 (19.5) | timeout |
| core_knee_deep | 5 / 61 / 66 / 5.67 (7.1) | 5 / 112 / 127 / 8.79 (10.3) | 5 / 61 / 67 / 6.08 (7.31) | 5 / 112 / 130 / 10 (10.6) |
| core_smooth_knee | 6 / 64 / 68 / 6.63 (8.39) | 6 / 233 / 247 / 17 (19.4) | 6 / 66 / 68 / 7.04 (8.51) | 6 / 256 / 272 / 16.2 (20.8) |
| ring_iron | 3 / 63 / 67 / 5.71 (5.24) | 3 / 145 / 162 / 8.59 (8.04) | 3 / 64 / 69 / 5.15 (5.94) | 3 / 150 / 169 / 8.18 (8.3) |

**Inexact Newton and lagging** (AMS on the tangent, PCG): Newton iterations / AMS setups / Krylov iterations (all solves) / cost in linear solves; the linear twin's static time.

| case | reference | Eisenstat-Walker | lagging 3 | both | linear twin (s) |
|---|---|---|---|---|---|
| shell_knee_50000_below | 0 / 0 / 82 / 2.86 (3.13) | 0 / 0 / 82 / 2.7 (3.01) | 0 / 0 / 82 / 3.06 (2.91) | 0 / 0 / 82 / - (2.86) | 10 |
| shell_knee_50000_knee_o1 | 57 / 57 / 30345 / 117 (277) | 48 / 48 / 1266 / 18.6 (34.9) | 57 / 41 / 31586 / 120 (253) | 47 / 42 / 1478 / - (43.3) | 2.36 |
| shell_knee_50000_deep_o1 | 33 / 33 / 12800 / 78.9 (134) | 27 / 27 / 968 / 13.6 (23.9) | 33 / 33 / 13175 / 65.3 (106) | 27 / 27 / 1043 / - (28.6) | 1.86 |
| shell_knee_50000_knee_capped | not converged (iteration_cap) | not converged (iteration_cap) | not converged (iteration_cap) | not converged (iteration_cap) | - |
| shell_smooth_50000_below | 2 / 2 / 227 / 4.59 (5.55) | 3 / 3 / 141 / 4.32 (5.38) | 2 / 1 / 227 / 4.92 (5.35) | 3 / 1 / 139 / - (4.59) | 10.4 |
| shell_smooth_50000_knee | 9 / 9 / 686 / 14.5 (12.7) | 9 / 9 / 156 / 8.52 (8.07) | 9 / 8 / 1034 / 15.6 (16.4) | 10 / 8 / 242 / - (8.85) | 10.5 |
| shell_smooth_50000_deep | 18 / 18 / 1693 / 36.3 (26) | 16 / 16 / 227 / 13.8 (13.8) | 18 / 18 / 2023 / 32.1 (27.6) | 16 / 16 / 302 / - (11) | 8.67 |
| shell_smooth_100_knee | 6 / 6 / 512 / 6.15 (10.1) | 6 / 6 / 155 / 3.54 (7.25) | 6 / 1 / 524 / 5.01 (9.67) | 6 / 1 / 157 / - (5.17) | 16.9 |
| shell_smooth_1000_knee | 6 / 6 / 503 / 7.31 (9.89) | 6 / 6 / 150 / 3.84 (7.22) | 6 / 1 / 537 / 5.21 (9.32) | 6 / 1 / 162 / - (5.32) | 15.7 |
| shell_smooth_10000_knee | 7 / 7 / 556 / 5.93 (10.5) | 7 / 7 / 151 / 3.78 (7.71) | 7 / 1 / 1002 / 7 (14.7) | 7 / 1 / 255 / - (7.69) | 17.5 |
| shell_knee_1000_knee | 17 / 17 / 1356 / 15.4 (23.9) | 18 / 18 / 231 / 7.87 (14.8) | 17 / 17 / 1572 / 14.8 (26.2) | 18 / 18 / 291 / - (15) | 16.5 |
| core_knee_knee | 14 / 14 / 1149 / 14.4 (19.7) | 14 / 14 / 190 / 8.52 (11) | 14 / 14 / 1476 / 18.2 (21.7) | 14 / 14 / 235 / - (10.1) | 12.3 |
| core_knee_deep | 5 / 5 / 378 / 5.67 (7.1) | 5 / 5 / 144 / 4.59 (4.97) | 5 / 1 / 388 / 6.09 (6.35) | 5 / 1 / 148 / - (4.36) | 10.9 |
| core_smooth_knee | 6 / 6 / 458 / 6.63 (8.39) | 6 / 6 / 136 / 4.38 (5.52) | 6 / 1 / 619 / 7.35 (9.15) | 6 / 1 / 180 / - (4.97) | 11.1 |
| ring_iron | 3 / 3 / 527 / 5.71 (5.24) | 4 / 4 / 487 / 5.1 (4.6) | 3 / 1 / 529 / 4.9 (6.25) | 4 / 1 / 487 / 5.25 (5.11) | 7.77 |

**Distance to a tightly converged solution** (exact steps to a relative residual of 1e-13, `tight`): the largest field difference over the sample points relative to the largest field there, and in parentheses relative to the field at that point; converged cells only.

| case | tight's residual (last step) | base | ew | lag3 | ew_lag3 | tangent_fgmres | secant_pcg |
|---|---|---|---|---|---|---|---|
| shell_knee_50000_below | 3.4e-14 (1.2e-08) | 4.1e-10 (1.3e-08) | 4.1e-10 (1.3e-08) | 4.1e-10 (1.3e-08) | 4.1e-10 (1.3e-08) | 4.1e-10 (1.3e-08) | 4.1e-10 (1.3e-08) |
| shell_knee_50000_knee_o1 | 8.6e-15 (9.9e-08) | 0 (0) | 4.4e-10 (2.2e-09) | 8.2e-13 (5.7e-12) | 6.1e-10 (4.3e-09) | 5.2e-13 (3.7e-12) | - |
| shell_knee_50000_deep_o1 | 4.3e-15 (3.5e-07) | 0 (0) | 1.7e-11 (5.2e-11) | 0 (0) | 1.7e-11 (5.2e-11) | 1.3e-12 (4e-12) | - |
| shell_smooth_50000_below | 3.4e-14 (3.7e-09) | 6.8e-10 (1.4e-09) | 6.8e-10 (6.1e-09) | 6.8e-10 (1.4e-09) | 4.9e-10 (1.1e-08) | 6.8e-10 (1.4e-09) | 6.8e-10 (1.4e-09) |
| shell_smooth_50000_knee | 2.7e-14 (3.1e-08) | 4.4e-10 (5.2e-10) | 6.1e-09 (2e-08) | 4.4e-10 (5.2e-10) | 3.3e-11 (2.3e-10) | 4.4e-10 (5.2e-10) | 4.4e-10 (5.2e-10) |
| shell_smooth_50000_deep | 1.0e-14 (3.8e-07) | 1.3e-07 (3.6e-07) | 1.6e-09 (4.5e-09) | 1.3e-07 (3.6e-07) | 1.6e-09 (4.5e-09) | 1.3e-07 (3.6e-07) | - |
| shell_smooth_100_knee | 2.0e-14 (9.0e-09) | 0 (0) | 7.5e-12 (4.4e-11) | 9.8e-16 (5.7e-15) | 4.9e-12 (1e-11) | 2.2e-15 (1.3e-14) | 1.7e-15 (1e-14) |
| shell_smooth_1000_knee | 3.7e-14 (8.2e-07) | 0 (0) | 3e-10 (2.1e-09) | 1.5e-14 (1e-13) | 2.6e-10 (1.8e-09) | 1.8e-14 (1.2e-13) | 2e-14 (1.3e-13) |
| shell_smooth_10000_knee | 2.7e-14 (1.3e-08) | 5.9e-13 (4.1e-12) | 5.8e-10 (4e-09) | 4.6e-13 (3.2e-12) | 7.4e-10 (5.1e-09) | 4.2e-13 (2.5e-12) | 4.2e-13 (1.5e-12) |
| shell_knee_1000_knee | 2.7e-14 (4.7e-10) | 4.1e-14 (3e-13) | 1.8e-10 (1.3e-09) | 4.1e-14 (3e-13) | 1.8e-10 (1.3e-09) | 3.6e-14 (2.3e-13) | - |
| core_knee_knee | 3.2e-14 (1.3e-10) | 2.2e-13 (4.3e-13) | 3.4e-10 (6.7e-10) | 2.2e-13 (4.3e-13) | 3.4e-10 (6.7e-10) | 2.2e-13 (4.3e-13) | - |
| core_knee_deep | 2.7e-14 (4.2e-08) | 0 (0) | 1.7e-11 (2.1e-11) | 9.1e-15 (2.1e-14) | 1.8e-11 (2.4e-11) | 4.6e-15 (1.5e-14) | 5.1e-15 (1.5e-14) |
| core_smooth_knee | 3.2e-14 (1.0e-08) | 2.2e-11 (3.4e-11) | 3.1e-10 (4.9e-10) | 2.2e-11 (3.4e-11) | 4e-10 (6.4e-10) | 2.2e-11 (3.4e-11) | 2.2e-11 (3.4e-11) |
| ring_iron | 2.0e-13 (1.4e-14) | 1.8e-14 (5e-14) | 1e-13 (1e-13) | 1.8e-14 (5.1e-14) | 2e-13 (2e-13) | 1.7e-14 (4.6e-14) | 2.1e-14 (5.9e-14) |

**Ranks**: Krylov iterations per step (mean / max) and cost in linear solves.

| case | configuration | 4 ranks | 8 ranks | 16 ranks |
|---|---|---|---|---|
| shell_knee_50000_knee_o1 | base | 535 / 775 / 254 | 531 / 788 / 277 | 527 / 752 / 189 |
| shell_knee_50000_knee_o1 | ew_lag3 | 84 / 288 / 69.5 | 69 / 158 / 43.3 | 48 / 190 / 50.8 |
| shell_knee_50000_knee_o1 | secant_pcg | not converged (linear_solve_failed) | not converged (linear_solve_failed) | not converged (linear_solve_failed) |
| shell_smooth_50000_knee | base | 67 / 74 / 13.5 | 68 / 74 / 12.7 | 66 / 72 / 13.5 |
| shell_smooth_50000_knee | ew_lag3 | 17 / 51 / 10 | 17 / 51 / 8.85 | 16 / 51 / 8.53 |
| shell_smooth_50000_knee | secant_pcg | timeout | 598 / 713 / 59.1 | 582 / 692 / 57 |

Code revisions of the cells: pre-0.3.0 study revision A (inferred): base, linear_twin, secant_fgmres, secant_pcg, tangent_fgmres, tangent_pcg; pre-0.3.0 study revision B (inferred): ew; pre-0.3.0 study revision C (inferred): lag3; pre-0.3.0 study revision D: base, ew, ew_lag1.5, ew_lag3, ew_lag6, lag3, linear_twin, secant_fgmres, secant_pcg, tangent_fgmres, tight; pre-0.3.0 study revision E: ew, ew_lag1.5, ew_lag3, ew_lag6.

<!-- newton_cost_3d:end -->
