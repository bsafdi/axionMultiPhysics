---
name: axionmultiphysics-design
description: Design, solve and compare axion dark-matter detectors with the axionMultiPhysics finite-element package - lumped-element detectors (toroid/ABRACADABRA, solenoid/DMRadio, CORE, custom geometries) and the beta modules for cavity haloscopes, SRF heterodyne cavities and dc SQUID readout chains. Use when the user asks to build, modify, optimize, visualize or evaluate a detector geometry, its pickup coupling, inductance, fields on superconductors, forces, scan reach, readout noise or cost.
---

# Designing axion detectors with axionMultiPhysics

## Tools
Prefer the `axionmultiphysics` MCP tools when they are available, and call `axionmultiphysics_guide` first. Otherwise
use Python in the environment where axionMultiPhysics is installed (`python -c "import axionmultiphysics"` succeeds
there) with `import axionmultiphysics as axmp`; setting `PYTHONDONTWRITEBYTECODE=1` keeps a source checkout free of
`__pycache__`. `axmp.build_info()` says whether the build has the 3D engine (`engine_3d`); the wheels do not.

## Workflow
1. Start from a template (`axmp.templates()`: toroid, solenoid, core) or write a design document
   (docs/design_format.md; magnetic materials: docs/guides/magnetic_materials.md). Geometry is axisymmetric (r, z)
   unless `"symmetry": "3d"`.
2. Validate (`d.validate()`); errors name the JSON path and give a hint: fix exactly that.
3. Solve (`d.solve(workdir=...)`), read `res.summary()`; check `res.data["warnings"]` and `res.data["checks"]`.
4. Look at the result: `res.png(view="section")` (open the PNG and inspect it), `res.png(view="3d")`,
   `res.export_html()` for the interactive viewer.
5. Interpret the result: F/F_req per benchmark, amplitude scale needed, peak fields
   at the requirement (winding peak against the 9 T / 16 T rules of thumb for NbTi / Nb3Sn; superconductor surface
   against Nb limits, ~86 mT with margin, 172 mT bare), cost metric (not a construction estimate), reach curve
   (`res.reach("optimistic")`), signal/noise PSD (`axionmultiphysics.plots.psd(res, f0)`).
6. Explore: `d.set(param=value)` and re-solve; parameter sweeps, shape sensitivities and
   optimization are available (MCP `sweep`, `sensitivities`, `optimize_design` (gradient-based),
   `optimize_global` (differential evolution), `optimize` (derivative-free, bounded Powell)).

## Physics conventions that matter
- Psi = (1/I) int A_I . B_lab d^3x [H T m^2 SI]; natural Psi = Psi_SI/mu0 [T m^3]. Phi_a = kappa_a Psi.
- Benchmarks (illustrative presets; give a design its own {name, Q, T, eta_A} for a real readout):
  optimistic (Q=2e7, T=10 mK, eta_A=0.1), conservative (Q=1e6, 30 mK, eta_A=10),
  conservative_solenoid (Q=1e5). F_req for the default scan (an illustrative target; set the design's `scan` section
  for your own search): 3 yr, 0.5-4.1 neV, DFSZ with C_QCD = 1.77.
- Superconductors: ideal Meissner bodies; default state "no net transport current"
  (field-cooled). RF pickup modes conserve fluxoid automatically. A toroid sheath needs
  `azimuthal_slit: true` (axisymmetric) or a real slit + port region (3D).
- A material of kind `soft_magnetic` (soft iron, steel, mu-metal, permalloy, ferrite; older name `iron`, still
  accepted, same results; built-ins `iron`, `iron_knee`) is warm and nonlinear (B-H law); its cost enters via mass. RF
  problems use its secant permeability (an object law: its small-signal model in the pickup problems, below).
  In a `background` field (axisymmetric and 3D) the law is taken at the total field and the stored
  energy is not defined: `energy_J`, `W_mag_J`, `g_factor`, `W_mag_at_req_J` and `cost` are null, with the finding
  `static.energy_undefined` (also in `warnings` as "<code>: <message>"); `reaction_secant_form_J` is no energy;
  energy and cost objectives refuse with that code (every optimizer, at the first evaluation). The force potential
  with a background is `interaction_potential_J` (any laws): -dPi/dx is the force at fixed currents, linkages and
  fluxoids (also reported without a background when a persistent circuit is present); without a background magnetic
  designs report `coenergy_J`. Magnetic bodies in contact get the gap-opening (virtual-gap) force; touching bodies
  form `forces.clusters`, whose total (volume form) is reliable and whose per-body split is an estimate
  (`forces.contact_split`; quote the cluster's total, resolve a gap for the split); structural magnetic regions carry the Maxwell traction and the interior magnetic
  stress in the mechanics (`mechanics.magnetic_stress_form`, dipole by default). A grid edge through
  a nonlinear soft-magnetic material or a bilinear grid is refused (`background.grid_edge_in_magnetic_region`,
  `background.bilinear_grid`; findings for linear regions; `background.magnetic_region_outside_grid` for material the
  grid misses); `background.not_curl_free` and `background.cancellation` check the background, with their values always
  in `background_checks` (`static.poloidal` in 2D, `static` in 3D); name the shielded volume as a region so the checks
  compare with its field; in 3D `static.gauge_bias` warns when the solver's gauge mass biases a shielded volume's
  field (above 1e-6 the proximal gauge refresh removes it by itself; `solver.static.gauge_refresh` 0 forbids it, 1 to 3
  forces it; docs/design_format.md).
- A `background` (3D) can be a uniform field or grid about any axis, a `loop` (`center`, `axis`, `radius`,
  `ampere_turns`), a `dipole`, a 3D grid of A (`grid_A`) or a `sum` of these (docs/design_format.md, "General
  background kinds"). The pickup flux then has an exterior term on the domain sphere (`checks.Psi_exterior`; its
  `fraction` is the part of Psi that rests on the field outside the domain, its `pickup_moment_A_m2_per_A` how much a
  shift of the magnet would change Psi). A uniform field off z needs `center` (a point on its magnet's axis), a
  `grid_A` `"gauge": "free_space"` (only if it is the free-space potential of all the sources) to enter Psi; otherwise
  set `"psi": false` on the term. Keep loops two element diameters from material and 0.1 R1 from the domain sphere;
  a point dipole must lie outside the domain sphere (`background.dipole_in_domain`), and with a pickup at least
  0.1 R1 outside it (`background.psi_not_established`, `source_on_domain_sphere`). The axisymmetric engine takes only
  backgrounds axisymmetric about z; full wave only the legacy two.
- A `soft_magnetic` material accepts an object B-H table, `"bh": {"law": "table", "H_A_m": [...], "B_T" | "M_A_m" | "J_T": [...]}` (checked with
  codes and row numbers; `mu_r` is then the table's initial slope; `out_of_range` "error" marks results beyond the table
  `law_out_of_range`). Other object laws: `langevin`, `brillouin`, `tanh`, `froehlich_kennelly`, `arctan` (`Ms_A_m` or
  `Js_T`, `a_A_m` or `mu_r_initial`), `brauer`, `marrocco` (cut where the permeability reaches vacuum's, warning
  `law.continued`), `smooth_knee`, `knee` (needs `allow_c0`), `expression` (a sandboxed formula of `B_mag` or `H_mag`
  with a required `range`), `temperature` (curves with `T_K`, evaluated at `at_T_K`, no extrapolation) and `effective`
  (time-harmonic amplitude curves of a base law). `axmp material design.json NAME` (CLI), `Design.material_report` and
  the MCP tool `material_report` report the law's checks, a sample and its assumptions; `axionmultiphysics.bh.read_curve`
  reads a delimited B-H file with units. Examples with sources: `examples/materials/`.
  An object law's pickup problems use `bh.small_signal.model`: "differential" (default; the tangent dH/dB at the static field),
  "secant", or "reversible" with measured `mu_r_parallel`/`mu_r_transverse` tables (equal at B = 0);
  `pickup.small_signal` reports it, and `law.small_signal_unmodelled` warns without reversible data while the `curve`
  is "unknown" or "anhysteretic", or "normal"/"initial" under bias (then an upper bound): give reversible data. Near
  saturation use order 2 and check mesh convergence of L_p. Such a design with windings reports `static.inductance`
  (incremental matrix and apparent inductances, per turn squared; nulls carry their reason). A `fullwave` sweep through
  an object law needs "reversible" data whose `f_Hz` rows cover every swept frequency (else `law.reversible_data_required`;
  eigenmodes through it are refused): the sweep then uses the complex bias tensor of the data at each point and
  frequency (PCHIP in ln f: give about 5 rows per decade for 1 % in Z on a relaxation, 16 Q per decade from f0/10 to
  10 f0 around a resonance line of quality Q; reciprocal only, no gyrotropic term; magnetic loss in `R_bulk_ohm`), reported in `fullwave.small_signal`; legacy `bh` strings are unchanged.
  A plug-in law (`"bh": {"law": "plugin", "library": ..., "parameters": {...}}`, a compiled C library,
  docs/guides/plugin_laws.md) is loaded only by `axmp solve --allow-plugins` or `Design.solve(allow_plugins=True)`, after
  checks at load (`law.plugin_refused` with the measured defect); the MCP server never loads one
  (`law.plugin_not_allowed`). Do not enable plug-ins for the user: loading one runs its code; ask them to run the solve
  themselves.
- Static nonlinear solves: `res.status` is "converged" or "not_converged" (`res.reason`: `iteration_cap`,
  `line_search_collapsed`, `linear_solve_failed`, `law_not_finite`, `continuation_step_underflow`); a non-converged
  solve still returns marked results (every derived block and benchmark carries `"status"`; `axmp solve` exits with
  status 3) and must not be quoted. `static.nonlinear` records the stages and per-region saturation statistics
  (`regions[...]["saturated_fraction"]`, `beyond_data_fraction`). The design key `solver.static` sets
  `initial_guess`, `continuation` ("auto" continues in the drive after an iteration cap), `newton_rtol`,
  `max_iterations` and (3D) `gauge_refresh` and `linear` (the linear solves inside Newton: `tolerance`
  "eisenstat_walker" for inexact Newton, `lagging` to keep the AMS hierarchy, `preconditioner` "secant", `krylov`
  "fgmres"; they change the cost, not the solution: see docs/validation/ams_robustness.md before choosing).
- Conductors: give a winding `"conductor": "nbti" | "nb3sn" | "rebco"` (or your own under
  `conductors`) to get real critical-current margins instead of the rules of thumb above:
  `res.conductors` and, per benchmark, `conductor_margins` report J_e and J_sc (fill factor), the field
  at the worst point of the winding (with the angle to the tape), Jc there, I/Ic, the short-sample
  scale and the temperature margin. `cost.load_line_cap` makes `optimize` respect it.
- HTS screening currents: an `hts` section (regions + drive waveform) solves the critical state
  (E-J power law) in designated superconducting regions while the static solve keeps the ideal model:
  `res.hts` gives the screening-current distribution, the screening-current-induced field at the
  field-of-view points, trapped flux after a ramp-down, AC loss per cycle and Psi recomputed with the
  critical-state field. Azimuthal screening currents only (poloidal static fields).
- Beyond magnetoquasistatics: a `fullwave` section (MCP `set_fullwave`) gives Z(omega), Psi(omega), the radiation Q
  and self-resonances. The axisymmetric model is the uniform-feed limit (readout circumference much smaller than the
  wavelength); slit and port resonances need a 3D design.

## Other detector types
These modules are **beta**: say so when you report their results.
- Cavity haloscopes: `cavity_presets` / `cavity_preset_limit` (published runs and the exclusion recomputed from their
  numbers), `cavity_scan` (scan rate, optimal coupling, live time to cover a band), `create_cavity` then
  `solve_design` (eigenmodes, form factor C, geometry factor G, Q0). Python: `axionmultiphysics.cavity`,
  `axionmultiphysics.haloscope`.
- SRF heterodyne cavities: `srf_design` (volume, frequency, RF power and cost metric for a scan), `srf_mode_pair`
  (figures of merit of a degenerate mode pair). Python: `axionmultiphysics.srf`, `axionmultiphysics.heterodyne`.
- dc SQUID readout: `squid_chain` (added noise of a two-stage chain), `squid_reach` (reach of a solved lumped-element
  design read out by it). Python: `axionmultiphysics.squid`.
- COMSOL and network tools: `export_comsol`, `inspect_comsol`, `import_comsol` (import is beta), and
  `export_touchstone` (S/Z/Y parameters of a full-wave sweep).
- Python only, no MCP tools: fluids (`axionmultiphysics.fluids`, MPI builds), scalar transport
  (`axionmultiphysics.transport`), chemistry (`axionmultiphysics.chem`) and cavity probe coupling
  (`axionmultiphysics.cavity_coupling`).

## Honesty rules
Report mesh convergence (solve with order=3 or a finer mesh) before quoting numbers; say when a
result depends on a sharp corner (field singularities) or on an idealization (perfect Meissner,
assigned Q). Never claim a design is feasible beyond what was computed.
