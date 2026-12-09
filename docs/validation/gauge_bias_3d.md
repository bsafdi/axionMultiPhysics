# Gauge bias of the 3D static solve with a background

The 3D static engine adds a gauge mass `eps_e = kappa nu_e / h_e^2` per element to the curl-curl operator, because
`curl(nu curl .)` is singular on gradients and AMS needs a definite operator ([ams_robustness.md](ams_robustness.md)).
`kappa` is `AXMP_GAUGE` (default 1e-12 at orders 1 and 2, 1e-11 at order 3). With a background the solve computes the
reaction potential u (B_tot = B_bg + curl u), and the mass acts on u. This page measures the resulting bias of the
solved fields against gauge-free solves, gives its mechanism, and checks the engine's estimate behind the warning
`static.gauge_bias`.

- Benchmark: `benchmarks/gauge_bias_3d.py`.
- Record: `benchmarks/records/gauge_bias_3d.json`.
- Tests: `tests/test_background_nonlinear_3d.py::test_gauge_bias_record` (the record: linear in kappa, the estimate
  against the measured bias, the linear twin, the refined cavity, the two shells warn) and `::test_gauge_bias_warning`
  (the estimate in the results of every design with a background and a law, the warning exactly when it exceeds the
  threshold 1e-6).

## Mechanism

To first order in kappa, the solve with the mass, (K + M_eps) u = b, differs from the gauge-free one by du with
K du = -M_eps u: the mass acts as a current density -eps u. Wherever the reaction cancels the background (a shielded
volume), u is close to -A_bg, so that current, eps A_bg, flows in the shielded volume's own vacuum, and its field is
compared with the small field left there. It does not depend on the iron's permeability except through the shielding
factor.

For a spherical cavity of radius a in a uniform field B0 along z, shielded by a factor S (field B0 / S inside), and
meshed at element size h, A_bg = (B0 / 2) rho e_phi, so the current is J = c rho e_phi with mu0 c = kappa B0 / (2 h^2).
Inside a high-permeability wall the tangential H vanishes at r = a; with A_phi = f(r) sin(theta),
f'' + 2 f' / r - 2 f / r^2 = -mu0 c r gives f = alpha r - mu0 c r^3 / 10, and (r f)' = 0 at r = a gives
alpha = mu0 c a^2 / 5. The field at the centre is 2 alpha = kappa B0 (a / h)^2 / 5, so the relative bias of the
cavity field is

    bias = (1/5) kappa S (a / h)^2.

It grows with the shielding factor and with the square of the number of elements across the cavity, and does not
depend on where the shield is (u's size does not enter the relative bias). Two nested shells multiply the shielding
factors, so no law fitted to single shells covers them.

## Estimate and warning

The engine computes this to first order for every design with a background and a nonlinear law: one more linear solve
with the converged tangent, K_T du = -M_eps u (du = 0 on the essential DOFs: the outer boundary and the
superconducting bodies). It reports |curl du| against |B_tot|, RMS over each region and over each shielded patch of the
region (an element and its face neighbours where RMS |B_tot| is below half the RMS |B_bg|, the patches of the
cancellation indicator), the patch's sums taken over its elements of the centre element's class (magnetic or not: a
patch that mixed iron and vacuum would report the iron's bias at a zero of the wall's field under the vacuum's name).
`static.nonlinear.gauge` always holds `kappa`, `estimated_relative_bias` (the largest of these), `threshold` (1e-6),
`method`, `region` (null for the unnamed vacuum) and, when a patch sets the largest value, `r_m`, `z_m`,
`location_m`; `regions` lists `max`, `over_region` and `over_shielded_patches` per region; `solve` the estimate's
linear solve (`iterations`, `relative_residual`, `converged`), which is not counted in `solver`. When the estimate
exceeds 1e-6 the design carries the coded warning `static.gauge_bias`, also in `warnings`, with these values in
`details`. The threshold is above the solves' own floor: at the default tolerances a converged solve's field in a
cavity shielded by a factor S is wrong by about 4e-12 S of that field (2e-8 behind the single shell, S ≈ 5.6e3; 1.4e-5
behind the nested shells, S ≈ 5.8e6; measured against tight solves, benchmarks/gauge_refresh_3d.py), so a threshold at
the solver tolerance 1e-9 warned on nearly every shielded design, at a level far below its discretization error. The
estimate is first order in kappa and a maximum over patches: an estimate, not a bound. Above the threshold the engine
now removes the bias itself: the proximal gauge refresh runs (up to 3 stages; one takes the bias to the solves' floor)
and the estimate is repeated for the bias that remains, so the warning stays only where the refresh cannot reach the
threshold (docs/validation/newton_robustness.md). The measurement below forbids the refresh
(`solver.static.gauge_refresh` 0) to see the bias it removes.

The extra solve costs one linear solve of the converged system. If it does not converge, a warning names it
(`static.nonlinear.gauge` is then not reliable; the design's own solves are not affected). It pins every
superconducting body (its fluxoid held, du = 0 there): for a body with a prescribed net current the solve with the
mass also moves the body's current lift, which the estimate leaves out, so there it is an approximation.

Designs without a law (linear magnetic materials) have the same bias (the linear twin below) and no estimate yet.

## Protocol

Spherical iron shells (inner radius 0.12 m, outer 0.15 m; knee law, B_sat 1.5 T) in a uniform background of
0.05 T, which keeps the wall below the knee, order 1 elements, `{"size": 0.12, "surface_size": 0.03}`. Seven cases:

| case | what it shows |
|---|---|
| `mu5e4_centred` | initial mu_r 5e4, centred on the z axis |
| `mu5e4_displaced` | the same centred at (0.3, 0, 0), where \|A_bg\| is larger |
| `mu1e3_centred` | mu_r 1e3 (a smaller shielding factor) |
| `mu5e4_centred_fine` | a surface size of 0.015 m (the wall's elements refined) |
| `mu5e4_cavity_refined` | the cavity named and meshed at 0.01 m |
| `mu5e4_linear` | a linear material of mu_r 5e4 (no law): the twin of `mu5e4_centred` |
| `two_shells_mu5e4` | two nested shells (0.08-0.09 m and 0.14-0.15 m), mu_r 5e4 |

Each case is solved at kappa = 1e-12, 1e-11, 1e-10 and gauge-free (`AXMP_GAUGE=0` with AMS's singular mode,
`AXMP_AMS_SINGULAR=1`), the reference; the gauge-free solve converged in every case. The observed quantities are B at
the cavity centre, in the outer wall and 0.25 m above the centre; the bias is the largest relative vector difference
from the gauge-free solve, which is the cavity's in every case.

## Results (lr7, Xeon Gold 6330, MPI build, one process)

Re-measured after the 3D Newton step lost its gradient part (the Armijo search of every iron design): the
biases and estimates at kappa 1e-10 are 2-7 % above the first measurement, the estimate still within 1 % of the bias.

| case | cavity field (µT) | S | bias at kappa 1e-12 | 1e-11 | 1e-10 | ratio 1e-10 / 1e-11 | estimate at 1e-12 | estimate / bias at 1e-10 | bias / (kappa S (a/h)^2) | warning at 1e-12 |
|---|---|---|---|---|---|---|---|---|---|---|
| `mu5e4_centred` | 8.98 | 5570 | 3.69e-8 | 2.70e-7 | 2.80e-6 | 10.4 | 2.81e-8 | 1.00 | 0.31 | no |
| `mu5e4_displaced` | 8.97 | 5573 | 3.89e-8 | 2.62e-7 | 2.59e-6 | 9.9 | 2.61e-8 | 1.01 | 0.29 | no |
| `mu1e3_centred` | 446 | 112 | 6.15e-10 | 5.09e-9 | 5.46e-8 | 10.7 | 5.48e-10 | 1.00 | 0.30 | no |
| `mu5e4_centred_fine` | 9.11 | 5490 | 4.86e-8 | 6.37e-7 | 6.77e-6 | 10.6 | 6.72e-8 | 0.99 | 0.77 | no |
| `mu5e4_cavity_refined` | 9.13 | 5475 | 2.42e-7 | 2.46e-6 | 2.53e-5 | 10.3 | 2.54e-7 | 1.00 | 0.32 | no |
| `mu5e4_linear` | 8.98 | 5570 | 3.24e-8 | 2.22e-7 | 2.14e-6 | 9.6 | none (no law) |  | 0.24 | none |
| `two_shells_mu5e4` | 0.0086 | 5.8e6 | 2.21e-5 | 2.21e-4 | 2.27e-3 | 10.2 | 2.30e-5 | 1.01 | 0.55 | yes |

S is the shielding factor 0.05 T over the gauge-free cavity field; in the last but one column a is the (inner)
cavity's radius and h the nominal element size in the cavity (0.03 m, 0.01 m for the refined cavity). Every solve
with a law converged in one Newton step (the wall stays below the knee) to a relative residual of 2-4e-11.

- **Linear in kappa.** From 1e-11 to 1e-10 the bias grows by 9.6-10.7 in every case. At 1e-12 the measured value
  carries, in addition, the gauge-free reference's own error (about 4e-12 S: 2e-8 of the single shells' cavity
  field), hence the smaller ratio there; the estimate is linear in kappa throughout (within 0.2 % from 1e-12 to 1e-10).
- **The estimate.** At kappa 1e-10, where both are linear, the estimate is the measured bias at the cavity's centre
  to 1.1 % in every case (0.99 to 1.011). Before its patches were restricted to one material class it read 1.20 for
  the refined cavity and 1.84 for the two shells: a patch at the cavity's wall that included iron elements reported
  the iron's bias at a zero of the wall's field under the vacuum's name (outside this record it read 9.8 on a cavity
  meshed at 6 mm and 440 on a half-saturated shell).
- **Not the iron's own mass.** The linear twin, whose iron carries a mass 5e4 times smaller, has 0.82 of the knee-law
  shell's bias; the mass in the law material's iron (scaled with the vacuum reluctivity) accounts for the rest.
- **The cavity's elements.** Meshing the cavity at 0.01 m instead of 0.03 m multiplies the bias by 9.4, the
  mechanism's (a / h)^2 (9); halving the surface size, the cavity's surface included, by 2.5.
- **The shielding factor.** mu_r 1e3 (S 112) instead of 5e4 (S 5570) lowers it by 51, the ratio of the shielding
  factors (50); displacing the shell changes nothing. Over the record bias / (kappa S (a / h)^2) is 0.24-0.55 with the
  nominal element size (0.74 on the fine mesh, whose cavity has surface elements of half that size): the formula
  gives the dependences and the order of magnitude, the engine's solve the value.
- **Two shells.** The bias is 2.2e-5 of the inner cavity's field at the default kappa (estimate 2.3e-5), 22 times
  the threshold: the warning's case, now refreshed by default. Against a converged reference
  (benchmarks/gauge_refresh_3d.py) the default gauge-free solve compared here is itself wrong by 1.4e-5 in that cavity,
  as large as the bias: at the default tolerances a field behind S ≈ 6e6 is good to about 2e-5 only, which nothing
  else reports. Against that reference the default gauged solve is off by 1.9e-5 (its gauge bias, which the estimate
  puts at 2.3e-5, and its own error together), and one refresh stage, one more Newton step, removes both: 9.8e-10 is
  left. The model this page gave before, C kappa mu_r (D / h)^2 with the iron's
  extent D and smallest element width h (fitted to the single shells), put it about 260 times too low; its own mesh
  case had already contradicted the (D / h)^2 (a bias 1.3-2.5 times larger on the mesh of half the surface size,
  against 4.5). It is withdrawn.

At the default kappa only the two shells exceed the threshold 1e-6; the single shells' 2.6-2.8e-8 is below it (and
at the gauge-free reference's own error of about 2e-8 of their cavity field, which is why a threshold at the solver
tolerance 1e-9 warned on every shielded design). Lowering `AXMP_GAUGE` reduces the bias in proportion, as long as
AMS stays robust (its limits are in [ams_robustness.md](ams_robustness.md)); a coarser mesh in the shielded volume
lowers it too, at the cost of the cavity field's discretization error (the cancellation indicator,
`background.cancellation`).
