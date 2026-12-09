# Magnetic materials

This guide is an overview of magnetic materials in axionMultiPhysics: linear regions, nonlinear (saturating)
soft-magnetic materials given by a B-H law, materials in an imposed background field, the nonlinear solve and its
record, small-signal models, energies and forces. Each section says what you can do and where the reference is. The keys and outputs
are specified in the [design format](../design_format.md), and the physics and its accuracy in the
[physics](../physics/index.md) and [validation](../validation/index.md) pages.

## Linear magnetic regions

A region of material `{"kind": "linear", "mu_r": 1000}` is a linear magnetic body with a constant relative
permeability. It responds to windings, superconductors and a background field in both static engines (a μ_r = 10
sphere in a uniform 1 T background has 2.500 T inside, the closed form), and the full-wave and pickup problems use
the same μ_r. In axisymmetric designs a thin high-permeability shield can be a zero-thickness curve with a
`thickness` instead of a meshed region: a
[thin magnetic layer](../design_format.md#thin-magnetic-layers), linear only
([physics](../physics/thin_magnetic_layer.md), [validation](../validation/thin_magnetic_layer.md)).

## Soft-magnetic materials: B-H laws

A material of kind `soft_magnetic` (soft iron, steel, mu-metal, permalloy, ferrite, ...) is nonlinear in every static
field. `iron` is the older name of this kind and is still accepted, with the same results. The law, H(B), is
single-valued (no hysteresis) and isotropic. It can be given in two forms.

**String laws.** The built-in materials `iron` and `iron_knee` (a knee law, μ_r = 1000, B_sat = 2 T), and custom
materials with `"bh": "knee"` (`mu_r`, `B_sat`) or `"bh": "table"` (`B` and `H` lists starting at (0, 0)). The
string forms are unchanged from earlier versions.

**Object laws** (`"bh": {"law": <kind>, ...}`). Each kind is checked when the design is read, with a coded error or
warning at the JSON pointer of the offending value. Every kind has an exact derivative and an energy, and is
admissible (by construction, by a check of its parameters or samples, or by a reported cut): its differential
permeability never falls below that of vacuum. The material's `mu_r` is then the law's initial relative
permeability. The kinds:

- **Tables** (`"law": "table"`): rows of H with B, M or J, a `resolution` for each column, the curve kind (`curve`:
  `"anhysteretic"`, `"initial"`, `"normal"` or `"unknown"`), and the continuation beyond the data (`out_of_range`:
  `"saturation"`, `"approach_to_saturation"` or `"error"`). They are interpolated by a monotone cubic in the
  magnetization. The checks are `law.not_monotone`, `law.below_vacuum` and `law.table_invalid` (errors, with the
  0-based row numbers), and the warnings `law.units_suspect`, `law.ends_before_saturation` and
  `law.initial_slope_undetermined`. A table that dips slightly can be accepted with its monotone fit
  (`"repair": "monotone_fit"`).
  Reference: [Tabulated B-H law](../design_format.md#tabulated-b-h-law-the-object-form-of-bh).
- **Analytic families:** `langevin`, `brillouin`, `tanh`, `froehlich_kennelly`, `arctan` (each with `Ms_A_m` or
  `Js_T`, and `a_A_m` or `mu_r_initial`); the reluctivity laws `brauer` and `marrocco`, cut where their permeability
  reaches that of vacuum (warning `law.continued`); `smooth_knee`; and `knee`, the object form of the legacy knee,
  which needs `"allow_c0": true` because its slope jumps.
- **Expression laws** (`"law": "expression"`): a formula of `B_mag` or `H_mag`, giving H, ν, B or M, with a required
  `range`. The formula language is sandboxed (numbers, the field, parameters and elementary functions) and its
  derivatives are exact. Admissibility is checked at 8000 sample points and reported as such.
- **Temperature families** (`"law": "temperature"`): curves of any single kind, each with its `T_K`, evaluated at
  `at_T_K`. The magnetization is interpolated linearly in T at fixed H. There is no extrapolation in temperature
  (`law.temperature_out_of_range`).
- **Effective curves** (`"law": "effective"`): the amplitude curve of a sinusoidal H or B for time-harmonic
  problems, by equal peak energy, equal average energy, or the first harmonic, computed from a base law.
- **Plug-in laws** (`"law": "plugin"`): a law compiled by the user ([below](#plug-in-laws), and the
  [plug-in guide](plugin_laws.md)).

The families, expressions, temperature families and effective curves are described in
[Analytic, expression, temperature and effective B-H laws](../design_format.md#analytic-expression-temperature-and-effective-b-h-laws).
A material with one of the example laws in [`examples/materials/`](../../examples/materials/README.md) (generic
laws with illustrative parameters, each with its source):

```json
"materials": {
  "soft_iron": {"kind": "soft_magnetic",
                "bh": {"law": "tanh", "Js_T": 1.8, "mu_r_initial": 5000.0, "curve": "anhysteretic",
                       "source": "generic soft iron: M = Ms tanh(H/a); illustrative parameters"}}
}
```

### Checking a law before you solve

`axmp material design.json NAME` prints the law report of a soft-magnetic material: its kind, initial permeability,
saturation polarization with its source, the largest secant and differential permeabilities over a sample, every
check and finding, and the assumptions of a single-valued curve. `--json` prints the report as JSON, `--at
B1,B2,...` evaluates H, dH/dB and the energy at given flux densities, and `--repair OUT.json` writes the monotone fit
of a table that the design refuses ([command line](../cli.md)). The same report is
`Design.material_report(name, B_T=None)` in Python, `axionmultiphysics.bh.material_report(design, name)`, and the
MCP tool `material_report`.

`axionmultiphysics.bh.read_curve(path, columns=None, source=None)` reads a delimited text file of H and B (or J, or M)
with unit conversion (A/m, kA/m, A/cm, Oe; T, mT, G, kG; emu/cm³). It returns a `table` law whose `source` records
the file and the conversions.

The COMSOL export writes a soft-magnetic material's law as the interpolation function of a `BHCurve` property group for a
Magnetic Fields study, sampled at the points of the law report. These lines are marked `UNVERIFIED`, and COMSOL
interpolates and extrapolates by its own rules
([the B-H curve of soft-magnetic materials](../comsol_export.md#the-b-h-curve-of-soft-magnetic-materials)).

## Nonlinear materials in a background field

A `background` is the static field of a magnet that is not part of the model: a uniform field, or an (r, z) grid,
for example a field map exported from another program and converted with `axionmultiphysics.background`. A
soft-magnetic material in a background is solved in the axisymmetric and the 3D static engines. The law is evaluated at
the total field, background plus reaction, and every consumer of the static state reads the material at that total
field: the pickup problems, the surface losses and the axisymmetric
full wave (the 3D full wave: [below](#full-wave-permeability-at-a-static-bias)). Reference:
[Background field](../design_format.md#background-field),
[Nonlinear iron in a background field (axisymmetric)](../design_format.md#nonlinear-iron-in-a-background-field-axisymmetric)
and, for 3D, "Nonlinear iron in a background (3D)" under
[3D designs](../design_format.md#3d-designs-symmetry-3d-requires-an-mpi-build).

The design is checked:

- A grid whose edge passes through nonlinear material is refused (`background.grid_edge_in_magnetic_region`, which
  names every region on the cut and the sheet current there). A bilinear grid with a nonlinear law is refused
  (`background.bilinear_grid`). With linear regions only, both are findings instead.
- Magnetic material wholly outside the grid sees no background (`background.magnetic_region_outside_grid`).
- Two indicators measure the background's quality where it matters: `background.not_curl_free` (the background's
  curl inside magnetic material acts as a current) and `background.cancellation` (in a shielded volume, where the
  reaction cancels the background, the background's interpolation error enters the computed field). Their values
  are always in `background_checks` (`static.poloidal` in 2D, `static` in 3D), and each becomes a warning above
  1 %. Name the shielded volume as a region, so that the checks compare with its field.
- In 3D, `static.gauge_bias` reports when the solver's gauge term biases a shielded volume's field, and the proximal
  gauge refresh removes the bias automatically above 1e-6
  ([validation](../validation/gauge_bias_3d.md)).

The stored energy of a design with a background and a nonlinear law is not defined (the background magnet's energy
is outside the model). `energy_J`, `W_mag_J`, `g_factor` and the cost are null, with the finding
`static.energy_undefined`, and the optimizers and cost metrics refuse such a design with that code. The force
potential is the interaction potential `interaction_potential_J` ([below](#energy-co-energy-and-forces)).

### Example: a saturating shell in a uniform background

This is the spherical shell of the tests' background cases (inner radius 0.12 m, outer radius 0.15 m; the 3D cases
`shell_table_uniform_coarse` and `_fine` of `tests/data/background_nonlinear_3d/cases.json` and their axisymmetric twin in
`tests/test_background_nonlinear_3d_vs_2d.py`), here with the tanh law above, in a uniform 0.5 T field. The bore is
a named vacuum region, so that the background checks compare with its field. Save it as `shell.json`:

```json
{
  "schema": "axionmultiphysics.design/1",
  "name": "saturating_shell",
  "materials": {
    "soft_iron": {"kind": "soft_magnetic",
                  "bh": {"law": "tanh", "Js_T": 1.8, "mu_r_initial": 5000.0, "curve": "anhysteretic",
                         "source": "generic soft iron: M = Ms tanh(H/a); illustrative parameters"}}
  },
  "regions": [
    {"name": "shell", "material": "soft_iron", "mesh_size": 0.005,
     "shape": {"difference": [{"disk": {"center": [0.0, 0.0], "radius": 0.15}},
                              {"disk": {"center": [0.0, 0.0], "radius": 0.12}}]}},
    {"name": "bore", "material": "vacuum", "mesh_size": 0.01,
     "shape": {"disk": {"center": [0.0, 0.0], "radius": 0.12}}}
  ],
  "background": {"type": "uniform", "Bz": 0.5},
  "mesh": {"order": 2, "size": 0.05, "surface_size": 0.005, "domain_radius": 0.6}
}
```

`axmp material shell.json soft_iron` checks the law first (the start of its report):

```text
material soft_iron: tanh law (object)
  initial relative permeability: 5000
  saturation polarization: 1.8 T (parameter)
  data: every B (closed form)
  largest relative permeability: secant 5000 at 0 T, differential 5000 at 0 T
  check admissibility: by_construction
```

Then solve it from Python:

```python
import axionmultiphysics as axmp

d = axmp.load("shell.json")
print(d.material_report("soft_iron")["mu_r_initial"])
res = d.solve(workdir="runs/shell")
print(res.status)                                   # "converged"
nl = res.data["static"]["nonlinear"]
print(nl["newton_iterations"], nl["relative_residual"])
print(nl["regions"]["shell"])                       # B_max_T, mu_r_differential_min, saturated_fraction, ...
print(res.sample([0.0], [0.0]))                     # the field at the centre of the bore
print(res.data["static"]["poloidal"]["background_checks"])
print([f["code"] for f in res.data.get("findings", [])])
```

It solves in about 10 s on one core (order 2, 12476 degrees of freedom), in 10 Newton iterations from the zero
start (relative residual 2.4e-14). What it reports:

- **The shell saturates.** `static.nonlinear.regions.shell` gives `B_max_T` 2.152, a mean |B| of 1.92 T, a smallest
  secant relative permeability of 6.1, and `saturated_fraction` 0.84 (the volume where the differential
  susceptibility is below a tenth of its initial value). The bore keeps 0.294 T of the 0.5 T at its centre.
- **Convergence.** At order 3 (`d.solve(..., order=3)`) the centre field is 0.2938 T, `B_max_T` 2.1525 and the
  saturated fraction 0.8416: the order-2 values hold to about 1e-3.
- **The unsaturated limit.** In 0.05 T the same shell is not saturated (`saturated_fraction` 0) and the field at the
  centre is 9.3e-5 T, between the closed forms of a linear spherical shell with μ_r 4890 and 5000 (9.41e-5 and
  9.21e-5 T; the shell's secant relative permeability lies between 4890 and 5000).
- **Findings.** The only one is `static.energy_undefined` (also in `warnings`): `energy_J` is null and
  `interaction_potential_J` is −3136.7 J. The axisymmetric engine represents a uniform background exactly, so both indicators
  are at round-off (`not_curl_free`: a field scale of 1.6e-14 T against the bore's 0.30 T; `cancellation`: 1.1e-12)
  and raise no finding.
- **Force.** The shell's axial force, zero by symmetry, is −0.029 N at order 2 and −1.7e-4 N at order 3 in the volume
  form (`forces["iron:shell"]`: result keys keep the older name; `method`); the surface form at order 2 is +0.14 N.

`axmp solve shell.json -o runs/shell` gives the same results on the command line, with exit status 0 (3 if the solve
had not converged).

The same shell in 3D needs an MPI build. The regions become solids, and the mesh block is a 3D one; save it as
`shell3d.json`:

```json
{
  "schema": "axionmultiphysics.design/1",
  "name": "saturating_shell_3d",
  "symmetry": "3d",
  "materials": {
    "soft_iron": {"kind": "soft_magnetic",
                  "bh": {"law": "tanh", "Js_T": 1.8, "mu_r_initial": 5000.0, "curve": "anhysteretic",
                         "source": "generic soft iron: M = Ms tanh(H/a); illustrative parameters"}}
  },
  "regions": [
    {"name": "shell", "material": "soft_iron",
     "solid": {"difference": [{"sphere": {"center": [0, 0, 0], "radius": 0.15}},
                              {"sphere": {"center": [0, 0, 0], "radius": 0.12}}]}},
    {"name": "bore", "material": "vacuum", "solid": {"sphere": {"center": [0, 0, 0], "radius": 0.12}}}
  ],
  "background": {"type": "uniform", "Bz": 0.5},
  "mesh": {"size": 0.12, "surface_size": 0.03, "order": 2}
}
```

`axmp.load("shell3d.json").solve(workdir="runs/shell3d", mpi_ranks=4)` (or `mpirun -n 4 axmp solve shell3d.json -o
runs/shell3d`) takes about 2 minutes on 4 cores (158 thousand degrees of freedom). The record is `static.nonlinear`
and the checks are in `static.background_checks`. It converges in 15 Newton iterations from the "transparent" start,
with inexact linear solves (the default within their scope, recorded in `static.nonlinear.linear`). The shell's
`B_max_T` is 2.156 and its saturated fraction 0.841 (2D: 2.152 and 0.842), and the field at the centre is 0.2955 T,
0.6 % above the 2D value. On this mesh the solve reports the warning `background.cancellation` at 1.2 % in the bore: the
representation error of the background in the elements, amplified where the shell cancels most of it, is a percent of
the remaining field there (it also shows as a transverse field of 2.5 mT at the centre, where symmetry gives none).
Refining the surfaces to `"surface_size": 0.02` (224 thousand degrees of freedom) halves the indicator to 0.6 %,
below the 1 % threshold, so the warning goes; the centre field becomes 0.29364 T, within 6e-4 of the 2D order-3 value,
and the transverse field falls to 53 μT. The shell's force, zero by symmetry, falls from about 2 N to 0.04 N in the
volume form between the two meshes, while the surface form stays between 39 and 57 N.

## The nonlinear solve: the `solver` key

Static fields with a soft-magnetic material are solved by Newton's method with an Armijo line search. The optional root key
`"solver": {"static": {...}}` sets the initial guess (`"zero"`, `"transparent"`, `"linear"` or
`"secant_background"`), the continuation (`"auto"`, the default, or an explicit schedule of drive factors), the
Newton tolerance `newton_rtol` and the cap `max_iterations`, and in 3D the gauge refresh and the linear solves inside
Newton (`linear`). Reference: [Static nonlinear solves](../design_format.md#static-nonlinear-solves-the-solver-key-the-record-non-convergence).

- **Continuation.** A stage that reaches the iteration cap is first extended once if it is still progressing, then
  continued in a drive factor: every source (windings, the background, fluxoids, circuit targets) is scaled by f, and
  f is stepped from 0 to 1. A solve that converged through continuation says so in `warnings`.
- **3D linear solves.** Within its measured scope (PCG with AMS, laws with an energy, no superconductor with a
  prescribed net current, no circuit) the 3D Newton iteration uses inexact steps by default (Eisenstat-Walker
  forcing), which take a median of 0.16 of the Krylov iterations of exact steps in the cost study. If the inexact
  stages do not converge, the solve is repeated with exact steps before a failure is reported.
  `"linear": {"tolerance": "fixed"}` gives exact steps throughout ([validation](../validation/ams_robustness.md#nonlinear-static-solves)).
- **Not converged.** A solve that does not converge still writes its results, from the last accepted drive factor
  (`state_factor`), and marks them: the top level, every derived block and every benchmark carry
  `"status": "not_converged"`, `warnings[0]` gives the reason, and `axmp solve` exits with status 3. In Python,
  `res.status`, `res.converged` and `res.reason` (`iteration_cap`, `line_search_collapsed`, `linear_solve_failed`,
  `law_not_finite`, `continuation_step_underflow`, or `law_out_of_range` with `"out_of_range": "error"`). Do not quote
  numbers from such a result. Sensitivities refuse it, and the optimizers count it as a failed evaluation.
- **The record** `static.nonlinear` (both engines) gives the stages, the iterations, the residual, the initial guess,
  the continuation, and per region with a law the largest |B| and H, the range of secant and differential
  permeabilities, and the saturated fraction of the volume. After a line-search collapse, a directional-derivative
  check says whether the law's energy and its H are consistent.

A summary of the robustness study is in [validation/newton_robustness.md](../validation/newton_robustness.md).

## Findings and refusals you can act on

The errors and findings about magnetic materials carry a stable `code` (with a few exceptions named below), the JSON
pointer of the value, and a hint. Every code is listed in the
[error-code table](../reference/error_codes.md). The ones specific to magnetic materials, and what to do:

| code | what it means | what to do |
|---|---|---|
| `law.not_monotone`, `law.below_vacuum`, `law.table_invalid` | a table that is not a valid curve (details give the rows; `law.below_vacuum` also gives `resolution_needed`) | fix the rows or the units, set the column's `resolution`, or write the monotone fit with `axmp material --repair` |
| `law.units_suspect` | an initial permeability above 2e6 or a saturation above 4 T | check for B in gauss or mT, or H in kA/m |
| `law.ends_before_saturation` | the data stop in the knee, so the continuation decides the field beyond them | extend the table, or choose `out_of_range` deliberately |
| `law.extrapolated` | the converged field exceeds the table at some points (`details.points`, `B_max_T`) | extend the data; with `"out_of_range": "error"` the result is marked `law_out_of_range` and the exit status is 3 |
| `background.grid_edge_in_magnetic_region` | the edge of a grid background passes through nonlinear material: a current sheet inside it | enlarge the grid or move its edge into air |
| `background.bilinear_grid` | a bilinear grid (kinks act as currents) with a nonlinear law | use the default Hermite interpolation |
| `background.magnetic_region_outside_grid` | magnetic material that the grid does not reach | extend the grid if that material should see the field |
| `background.not_curl_free` | the background's curl inside magnetic material is a spurious current (per region: current density, sheet, field scale) | use a finer or harmonic grid, or a field that satisfies curl B = 0 there |
| `background.cancellation` | in a shielded volume, the background's representation error is a significant part of the remaining field (a lower estimate of the error) | refine the mesh there or raise the order |
| `static.energy_undefined` | no stored energy with a background and a nonlinear law; energy and cost outputs are null | use `interaction_potential_J` for forces and other objectives for optimization |
| `static.gauge_bias` (3D) | the gauge term biases a shielded volume's field above 1e-6 | let the automatic gauge refresh run (`solver.static.gauge_refresh`) |
| `law.small_signal_unmodelled`, `law.reversible_data_limits` | the pickup problems' permeability is not determined by the data ([below](#small-signal-models-and-inductances)) | give reversible small-signal data |
| `forces.surface_form`, `forces.layer_squeezed`, `forces.contact_split` | a force computed by a less accurate method, or a cluster whose split among bodies is uncertain | resolve the layer around the body, or quote the cluster's total |
| `route.not_implemented` | a valid combination that this version cannot solve (for example the critical-state analysis with a background and a nonlinear law, or a 3D persistent circuit with nonlinear iron) | see "Not yet supported" below |

A solve that stops (exit status 3) names its reason in `static.nonlinear.reason`; the
[reference](../design_format.md#static-nonlinear-solves-the-solver-key-the-record-non-convergence) says what each
means, and an explicit continuation schedule or a different initial guess are the usual remedies for
`iteration_cap` and `continuation_step_underflow`.

## Small-signal models and inductances

The pickup problems (L_p, Ψ, `pickup.losses`) are linear problems about the converged static state. With a string
law they use the secant permeability B/H at the static field. With an object law they use its small-signal model,
`"small_signal": {"model": ...}` inside the `bh` object:

- `"differential"` (the default): the tangent dH/dB along the static field and the secant across it (a tensor);
- `"secant"`: ν(|B0|) in every direction, as the string laws;
- `"reversible"`: measured complex relative permeabilities along and across the static field (`mu_r_parallel`,
  `mu_r_transverse`, tables over frequency and static |B|).

`pickup.small_signal` reports the model used for each material. Without reversible data, the warning
`law.small_signal_unmodelled` says when the curve's slope is not what a small signal sees: under a bias a small signal
follows a minor loop, so the `differential` result along the bias is an upper bound. Near saturation the differential
permeability changes much faster than the bias, so use second-order elements and check that L_p converges in the
mesh. `pickup.L_p_data_uncertainty_H` bounds the effect of the table's interpolation on L_p (not the measurement
uncertainty of the data).

A design with an object law and windings reports `static.inductance`: the incremental inductance matrix (the static
model linearized about its state) and the apparent inductances, per turn squared. Entries that are not defined are
null, with their reason. Reference: "Small-signal model" and "Inductances" under
[Tabulated B-H law](../design_format.md#tabulated-b-h-law-the-object-form-of-bh).

## Energy, co-energy and forces

- **Without a background**, `energy_J` is the stored energy ∫ w(B) dV, and a design with magnetic material also reports
  `coenergy_J`. The force on a body is +∂W'/∂x at fixed currents and −∂W/∂x at fixed linkages and fluxoids.
- **With a background**, `interaction_potential_J` is the force potential, for any laws: minus its derivative under a
  rigid displacement of a body is the force at fixed currents, linkages and fluxoids. A design with a persistent
  circuit reports it without a background too.
- **Forces on bodies.** Superconductors and isolated magnetic bodies get the volume form of the Maxwell stress over a
  vacuum layer around them, which converges at the rate of the energy (observed orders 1.9 and 4.0 at element orders
  1 and 2 for a superconducting sphere in the axisymmetric engine, against 0.8 and 2.0 for the surface form). The
  surface integral is kept beside it (`Fz_surface_N`, 3D `F_surface_N`), and `method` names the form
  used. Magnetic bodies in contact get the force of a virtual gap (the holding force), with `contact` per
  neighbour. Touching bodies form `forces.clusters`, whose total is the volume form; the split among the bodies is an
  estimate with its residual. `closure` sums every force (Newton's third law).
- **Magnetic loads in the mechanics.** Structural magnetic regions carry the Maxwell traction on their faces and the
  interior magnetic stress (`mechanics.magnetic_stress_form`: `"dipole"` by default, or `"minkowski"`);
  `Results.sample_mech` gives that stress as `tau_*`. A magnetic region that carries a winding's current is refused
  (`mechanics.magnetic_current_region`).

Reference: [Energies and forces with magnetic materials](../design_format.md#energies-and-forces-with-magnetic-materials);
formulas and accuracy: [physics/forces.md](../physics/forces.md).

## How accuracy is reported

- **The nonlinear solve:** `static.nonlinear.relative_residual` and, in 3D with the linear-solve record,
  `last_step_field_change`. A residual is not a field accuracy: in unsaturated high-permeability iron a relative
  residual r bounds the field only to about μ_r r.
- **The background:** `background_checks` (curl and cancellation indicators) and, in 3D, `static.gauge_bias`.
- **The law:** the law report's checks; `law.extrapolated` and the regions' `beyond_data_fraction` for fields beyond
  the data; `pickup.L_p_data_uncertainty_H` for the interpolation of a table.
- **Forces:** `method`, `layer_thickness_m` and `layer_min_elements` per body; the residual of a cluster's split; the
  `closure` sum. No finding covers coarse air around a body: in the measured 3D case, air of `mesh.size` 0.08 m around a
  sphere put its volume-form force off by 1.4 % to 2.9 % (0.2 % at 0.03 m), so resolve the air around a body whose force
  matters ("Limits" in [physics/forces.md](../physics/forces.md#limits)).
- **Discretization:** as for every result, solve again at order 3 or on a finer mesh and quote only digits that do not
  change. Near saturation the pickup's inductance needs second-order elements: for an iron sphere biased to 1.99 T,
  the sphere's contribution to L_p was off by 51 % (2D) and by a factor of about 2 (3D) at order 1, and by 0.2 % to
  6.6 % at order 2 (the table under "Resolution near saturation" in the
  [reference](../design_format.md#tabulated-b-h-law-the-object-form-of-bh)).

The evidence behind these statements: [validation/newton_robustness.md](../validation/newton_robustness.md),
[validation/ams_robustness.md](../validation/ams_robustness.md#nonlinear-static-solves),
[validation/gauge_bias_3d.md](../validation/gauge_bias_3d.md), "Accuracy, measured" in
[physics/forces.md](../physics/forces.md#accuracy-measured), the independent nonlinear shell solver
[`benchmarks/nonlinear_shell_solver.py`](../../benchmarks/nonlinear_shell_solver.py), and the closed-form references
in [`tests/reference/`](../../tests/reference/).

## Plug-in laws

A law can also be your own compiled code, written in C (or any language with a C interface) against the header
`axionmultiphysics/magnetic_law_plugin.h` (interface version 1), which ships with the package in the directory that
`axionmultiphysics.plugin_include_dir()` returns. The [plug-in guide](plugin_laws.md) has the C interface, a complete
example and every check; the reference is [Plug-in B-H laws](../design_format.md#plug-in-b-h-laws).

```json
"core": {"kind": "soft_magnetic",
         "bh": {"law": "plugin", "library": "plugins/libmy_law.so",
                "parameters": {"Js_T": 1.8, "mu_r": 5000}, "sha256": "<64 hexadecimal digits, optional>"}}
```

- **Loading is explicit.** Loading a library runs its code, so only a solve that enables plug-ins loads one:
  `axmp solve design.json --allow-plugins`, or `Design.solve(..., allow_plugins=True)`. Without the switch the solve
  is refused with `law.plugin_not_allowed`. Scans, sweeps, sensitivities and the optimizers refuse such a design, and
  the MCP server never loads a plug-in (it reads plug-in designs only when it was started with
  `--accept-plugin-designs`). `axmp validate`, `resolve` and `material` read the plug-in object without loading it.
- **Pinned and recorded.** The library is read once into a sealed in-memory copy, whose SHA-256 is checked against
  `sha256` before anything opens it, and every solve with a plug-in records the digest and the law's checks in
  `results.plugins`.
- **Checked at load.** Before any engine sees the law, it is evaluated on a fixed sample: finite values, zero field at
  the origin, the tangent and the energy against differences of H, admissibility, and thread safety when the solve
  may use several threads. The first failing check refuses the law with `law.plugin_refused`, whose
  `details.check` names the check and the measured defect.
- **In the engines** a plug-in is used wherever a built-in law is: the static solves of both engines, a background
  field, the static toroidal field, the pickup problems (with the `small_signal` and `curve` keys of every object
  law), forces and energies. The engines take isotropic laws: a plug-in that declares anisotropy, a tangent that is
  not symmetric or a law state is loaded and checked, then refused with `route.not_implemented`
  (`details.feature`). Plug-ins run on Linux. The cross-section and imported-mesh full-wave engines refuse plug-in
  designs.

## Full-wave permeability at a static bias

Full-wave sweeps reach frequencies where the static law no longer describes the material: its tangent and secant
hold well below the material's relaxation and gyromagnetic frequencies. A sweep (`fullwave`) through a region of an
object law therefore takes that law's measured reversible data, `"small_signal": {"model": "reversible",
"mu_r_parallel": {...}, "mu_r_transverse": {...}}` ([above](#small-signal-models-and-inductances)), and needs
frequency rows that cover every swept frequency. Otherwise the design is refused with `law.reversible_data_required`
(`details.uncovered_f_Hz` gives the frequencies the data miss). A design without a sweep needs no reversible data.

- At each point the sweep takes the complex relative permeability tensor μ_t (I − e eᵀ) + μ_p e eᵀ at the static
  total field B0 = |B0| e (a background included) and the sweep frequency. Both full-wave engines take it; the 3D
  engine as a 3x3 tensor at each quadrature point.
- The data are interpolated in frequency by a monotone piecewise cubic (PCHIP) in ln f, and linearly in |B0| between
  columns. The accuracy is that of the rows: for a relaxing material about 5 rows per decade give 1 % in Z.
- Im μ > 0 is a magnetic loss. It enters the bulk losses, `R_bulk_ohm` and the power balance.
- `fullwave.small_signal.<material>` reports the data used, the largest bias, the points beyond the last column,
  whether the data are dispersive or lossy, and the tensor's form.
- String laws keep their behaviour: the secant at the static field in the axisymmetric full wave, and the unbiased
  `mu_r` (with a warning) in the 3D full wave.
- Limits: the tensor is the reciprocal part only (no gyrotropic term). Eigenmodes through an object-law region are
  refused (`route.not_implemented` at `/fullwave/modes`: sweep the frequency and read the resonance from Z), as are a
  3D PML region of an object law and a scattering boundary on one with a static field. With dispersive data the 3D
  error indicator is withheld and the stored energies are not exported. Adaptive 3D bands are split at the data's
  rows, and each interval is fitted separately.

Reference: "Full wave" under [Tabulated B-H law](../design_format.md#tabulated-b-h-law-the-object-form-of-bh) (the
tensor, the interpolation and its measured accuracy, every consumer), and the split of adaptive bands in
[physics/adaptive_sweep.md](../physics/adaptive_sweep.md).

## General background fields

This capability is **beta**. Besides the uniform field and the (r, z) grid about the z axis, a `background` can be one
of the following kinds, or a `sum` of them (at most one grid term):

```json
{"type": "uniform", "B": [0.0, 0.002, 0.01], "center": [0.05, 0.0, 0.0]}
{"type": "grid", "r": [...], "z": [...], "Br": [...], "Bz_grid": [...], "center": [0.0, 0.3, 0.0], "axis": [0.0, 1.0, 1.0]}
{"type": "loop", "center": [0.0, 0.0, 0.4], "axis": [0.0, 0.0, 1.0], "radius": 0.5, "ampere_turns": 2.0e4}
{"type": "dipole", "center": [1.2, 0.0, 0.0], "moment_A_m2": [0.0, 0.0, 150.0]}
{"type": "grid_A", "file": "stray_field_A.json", "gauge": "free_space"}
```

- **Which engine takes what.** The 3D static engine takes every kind. The axisymmetric engine takes those that are
  axisymmetric about the z axis (others: `background.not_axisymmetric`). Full wave takes only the uniform field and
  the grid about the z axis.
- **A 3D grid of the vector potential** (`grid_A`) is the way to give a map that is not axisymmetric; B is the curl of
  a C1 tricubic interpolant of A, so it is divergence-free. Its accuracy is set by A, gauge part included: give A in a
  smooth gauge. `axionmultiphysics.background` has the helpers `A_from_B_grid`, `loop_field`, `dipole_field`,
  `coil_loops` and `evaluate_background`.
- **Sources near material.** A loop or a dipole within two element diameters of material is refused
  (`background.source_in_material`), the warning `background.source_near_material` says when the background varies
  too fast for the mesh of a region, and a point dipole must lie outside the domain sphere
  (`background.dipole_in_domain`).
- **The pickup flux.** When the background's potential is not azimuthal about an axis through the centre of the
  domain (an off-axis magnet, a tilted loop, a `grid_A`), Ψ gains an exterior term, reported in `checks.Psi_exterior`
  with the fraction of Ψ that rests on the field outside the mesh. Such a term needs the free-space potential of the
  source: a uniform field off the z axis needs `center` (a point on its magnet's axis) and a `grid_A` needs
  `"gauge": "free_space"`, or the term carries `"psi": false`, which keeps it out of Ψ but not out of the static
  problem (`background.psi_not_established` otherwise).

Reference: [General background kinds (beta)](../design_format.md#general-background-kinds-beta); the potentials, the
pickup flux's exterior term, the engines' rules and the measured accuracy:
[physics/general_backgrounds.md](../physics/general_backgrounds.md).

## Not yet supported

These are not modelled in this version. Where a design asks for one, the code that refuses it is given.

- **Nonlinear thin layers.** A thin magnetic layer is linear: a `soft_magnetic` layer is refused (an error at the
  curve's `material`), and so is a layer next to a nonlinear soft-magnetic material. Mesh a saturating shield through its
  thickness as a soft-magnetic region.
- **Thin shells in 3D.** Thin magnetic layers are axisymmetric only; a 3D design with one is refused (an error at
  `/curves/<i>/thickness`).
- **Permanent magnets and remanence.** Every law passes through the origin: a table with a remanent origin is refused
  (`law.table_invalid`), an expression law that is not zero there too (`law.expression_invalid`).
- **Anisotropic laws.** The laws are isotropic; a plug-in law that declares anisotropy is refused
  (`route.not_implemented`).
- **Hysteresis and ramp histories.** A law is a single-valued curve; `curve` records what the data are. A small
  signal under bias is described by reversible data, not by a minor-loop model.
- **Transient eddy currents with soft-magnetic materials.** These are solved in static fields, and the RF problems
  are linear about the static state. The critical-state (`hts`) analysis takes them at their initial permeability and refuses a
  background with a nonlinear law (`route.not_implemented` at `/hts`).
- **Magnetostriction.** The mechanics loads magnetic regions with the magnetic stress, without a magnetostrictive
  strain.
- **The gyrotropic RF tensor.** The small-signal and full-wave tensors are reciprocal; there is no Polder
  (antisymmetric) term.
- Also: a 3D persistent circuit with a soft-magnetic material is refused (`route.not_implemented` at `/circuits`), and adjoint
  sensitivities need linear materials (with a nonlinear law use `method="fd_remesh"`;
  [shape optimization](optimization.md)).
