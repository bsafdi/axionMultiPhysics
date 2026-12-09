# Robustness of the static nonlinear solves

The static Newton solves of both engines (docs/design_format.md, "Static nonlinear solves"): initial guesses,
automatic continuation in the drive, the line search, and the proximal gauge refresh of the 3D engine. Measured on
lr7 (Xeon Gold 6330, MPI build, one process) with the designs of `tests/test_newton_robustness.py` and
`tests/test_newton_robustness_3d.py`; every converged solve agrees with the others of its design to round-off.

## Strategy matrix (axisymmetric)

A thin spherical shell (radius 0.1 m, thickness / radius 1e-2) of a tabulated Frohlich-Kennelly law (initial μ_r
about 5e4, J_s 1.5 T; `tests/_newton_cases.py`), order 2, 20 028 elements, in a uniform or a gradient background
(±50 % of B_z across the shell), driven from far below the knee (B0 = 1e-4 T: the wall at about 0.015 T) through
the knee (7e-3 T: the wall at about 1.05 T) to deep saturation (1 T). Newton iterations from each initial guess, and
the largest field difference at eight points (cavity, wall, outside) against the `zero` start, relative to the largest
field among them (`test_strategy_matrix`, `AXMP_SLOW=1`):

| background, drive | zero | transparent | linear | secant_background | largest difference |
|---|---|---|---|---|---|
| uniform, far below | 3 | 3 | 3 | 2 | 1.3e-13 |
| uniform, knee | 5 | 5 | 4 | 4 | 3.7e-14 |
| uniform, deep | 12 | 12 | 20 | 21 | 1.1e-12 |
| gradient, far below | 3 | 3 | 3 | 2 | 9.1e-13 |
| gradient, knee | 5 | 5 | 5 | 4 | 5.8e-14 |
| gradient, deep | 9 | 9 | 17 | 21 | 3.6e-16 |

With a background-only drive the transparent start is the zero start (iron at the vacuum permeability and no other
source). The linear and secant starts help below and at the knee and cost iterations in deep saturation, where a
start at high permeability shields the wall from the field it saturates in; the default `zero` is never worse than
the best by more than one iteration here.

## Continuation, and the extension of a capped stage

The automatic continuation starts only after the iteration cap at the full drive; a capped full-drive stage whose
residual is at most 1e-4 of its drive's (Newton's endgame) is first extended once from its own iterate. Measured on
lr7 (MPI build, one process; the tests named, the stages printed by them):

| design | cap | stages: factor (from) result iterations | total | result |
|---|---|---|---|---|
| table-law sphere in 0.6 T (2D, `test_iteration_cap_converges_through_continuation`; 5 iterations uncapped, 1.2e-4 after 3) | 3 | 1 (0) cap; 0.5 (0) conv; 1 (0.5) cap; 0.75 (0.5) conv; 1 (0.75) cap; 0.875 (0.75) conv; 1 (0.875) cap; 0.9375 (0.875) conv; 1 (0.9375) conv; 3 each | 27 | converged; 5.3e-12 from the uncapped solution |
| the thin shell above, uniform, deep (2D, `test_a_progressing_capped_stage_is_extended`; 12 uncapped) | 5 | 1 (0) cap 5, relative residual 8.7e-6; its extension converges | 10 | converged without continuation, the uncapped solution |
| the same | 4 | 1 (0) cap 4 (4.7e-4: not progressing); 0.5 and 0.25 from 0 cap (9.9e-4, 4.9e-4); 2^-7 from 0 converged; every larger trial capped | | `continuation_step_underflow` at 2^-7 + 2^-10: at its knee drive (1/128 of the full one) every stage needs 5 iterations or more |
| table-law shell in a gradient (3D, `shell_table_gradient_coarse`, `test_iteration_cap_converges_through_continuation_3d`; 9 uncapped) | 5 | 35 stages, steps from 1/2 down to 1/64 and up again, 4 or 5 iterations each | 163 | converged; 3.7e-14 from the uncapped solution |
| an open cylindrical knee shield (3D; r 0.10-0.11 m, \|z\| ≤ 0.25 m, μ_r 5e4, B_sat 1.5 T, 0.05 T axial; order 1; `test_open_cylinder_at_its_knee_is_extended_not_continued`) | 40 (default) | 1 (0) cap 40, relative residual 2.1e-7; its extension converges in 2 | 42 | converged, relative residual 5.5e-12, the wall at 1.54 T (59 % of its volume saturated) |

The open cylinder does not stall: its plain solve needs 42 iterations, two beyond the default cap (measured with
continuation off and a cap of 150). Its residual is not monotone at the knee (4e-5, 2e-4, 1e-5, 1e-4, 2e-6, ...)
while the merit falls at every iteration and the Armijo steps shrink to 1/2048: the last active-set changes before
the finite termination of a piecewise-linear law (the last step takes the residual from 5e-6 to 6e-11). Before the
extension existed the continuation spent 172 iterations (15 min) on it, from the half drive (below the knee) through
three quarters, where 2 more iterations sufficed; and the stage from the half drive to the full one ran twice from the
same state (40 iterations), which the rule no longer allows (the step after a clipped trial is the step tried).

For laws with a kink or a sharp knee a smaller drive step does not buy fewer iterations (the 3D shell's stages need 4
or 5 whatever the step; the 2D shell's knee drive needs 5): continuation then converges slowly or not at all, and the
extension, which keeps the iterate, is the better use of the iterations when the stage is in its endgame. The
automatic continuation remains for a stage that is capped far from its solution.

## The 3D line search on the step without its gradient part

An iron design without a background (`iron_no_background`), solved with the Armijo search: at a relative residual of
8.8e-7 the Newton step's slope was +0.032 J (merit 6.26e6 J), where the previous iteration's -1.03 J and quadratic
convergence predict about -1e-6 J; every trial failed and the solve ended `line_search_collapsed`. The directional
check passed, conclusively (the merit's central difference 0.0323 J agreed with the slope, which at h = 1e-2 is 14
times the merit's round-off), so the merit truly rose along the step:
the step's gradient part, which changes no field and which the solve (on a right-hand side cleaned of gradients, to
a relative tolerance) leaves arbitrary, met the merit's gauge-mass and load terms. The step now loses that part
before the search.

## The proximal gauge refresh, and why it runs automatically above the threshold

Measured with `benchmarks/gauge_refresh_3d.py` (record `benchmarks/records/gauge_refresh_3d.json`; lr7, one process
per solve, order 1, the gauge-bias record's knee-law shells of μ_r 5e4 in 0.05 T). The reference is converged further
than the bias: the gauged solve at κ = 1e-12 with the refresh forced, the linear solves' tolerance 1e-14 and
`newton_rtol` 1e-12 (one refresh stage ran: the estimate after it was below 1e-6). Largest relative difference from
it at the cavity's centre, in the outer wall and outside (the cavity's, in every row):

| design | κ | refresh forbidden | estimate | one stage | estimate after it | automatic (default) |
|---|---|---|---|---|---|---|
| single shell (S ≈ 5.6e3) | 1e-12 (default) | 1.9e-8 | 2.8e-8 (no warning) | 1.8e-12 | 1.2e-16 | not run (below 1e-6): as forbidden |
| | 1e-11 | 2.5e-7 | 2.8e-7 | 1.8e-12 | 1.1e-14 | not run |
| | 1e-10 | 2.8e-6 | 2.8e-6 (warning) | 1.8e-12 | 1.4e-12 | one stage, no warning |
| nested shells (S ≈ 5.8e6) | 1e-12 (default) | 1.9e-5 | 2.3e-5 (warning) | 9.8e-10 | 1.4e-12 | one stage, no warning |
| | 1e-11 | 2.2e-4 | 2.3e-4 | 1.3e-9 | 1.4e-10 | one stage |
| | 1e-10 | 2.3e-3 | 2.3e-3 | 3.5e-10 | 1.4e-8 | one stage |

The default gauge-free solve, the reference of the gauge-bias record, is itself wrong by 2.0e-8 (single shell) and
1.4e-5 (nested shells) against this reference: about 4e-12 S of the cavity's field, the solves' own floor at the
default tolerances (docs/validation/gauge_bias_3d.md). One refresh stage takes the bias to that reference's level in
every row: a stage is iterated Tikhonov regularization, whose source is M_ε times the previous bias instead of M_ε u,
so it multiplies the bias by about the bias's own relative size, and, being one more Newton step from the converged
state, it also removes the default solve's own error. After the stage the estimate (the same one solve with the
stage's change of u in place of u) is far below the threshold, so the warning no longer fires on a refreshed solve.
(An earlier measurement against the default gauge-free solve read the reference's own error, 2.5e-5 on the nested
shells, as a bias that one stage only halved; and the estimate then used the stage's change itself, the bias removed,
so a refreshed design kept the warning.)

Cost (static solve times of one process, from the record; a shared node, so to about 20 %): refresh forbidden
8.0-11.4 s; with one stage 14.8-18.3 s, of which the stage (one Newton iteration, its change of B and the
gradient-part projection) takes 4.3-5.4 s and the estimate's solve after it 1.5-1.6 s. The refresh therefore runs where it matters: by default when the one-solve estimate, which
every design with a background and a law computes, exceeds the warning threshold 1e-6 (up to 3 stages, stopping when
the estimate after a stage is at most 1e-6). A design below the threshold runs no stage and its results are those of a
solve with the refresh forbidden, to the last bit (the single shell at the default κ above, every G0 and harness
design). `solver.static.gauge_refresh` n forces up to n stages (the first always); 0 forbids it. A 3D iron design
without a background has no estimate: it is refreshed only when it asks, and stops on its global change of B
(below 1e-7), which cannot see a shielded volume; at the default κ its stage starts below what the solves resolve
(the test case `iron_no_background`: relative residual 4.9e-12, the stage's first solve on a right-hand side at
round-off misses its bound) and records that nothing was measured.
