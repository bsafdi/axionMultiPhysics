# Design notes

This page records why axionMultiPhysics is built the way it is: the formulations, conventions, solver choices and
dependency rules that the code relies on. Each note states the choice and its reason. The physics pages give the
equations, and the validation pages the evidence.

## Architecture

- **A C++ core on MFEM, Python as the interface.** The physics layer (formulations, constraints, post-processing)
  is axionMultiPhysics's own, on top of MFEM's finite-element spaces and assembly. Python builds designs, runs solves
  and inspects results; the readout networks, haloscope sensitivity, SQUID chains and COMSOL bridges are pure Python,
  because they are small dense problems or file formats.
- **One viewer.** A single three.js viewer, shipped with the package, serves the Jupyter widget, single-file HTML
  export and the live viewer server; PNG snapshots come from a software rasterizer in C++, so images need no
  browser or display.
- **Long MCP jobs run in a worker subprocess**, not a thread: a job is stopped by signalling its process group (the
  solver also starts `axmp-mesher`), and a crash in the solver cannot take the server down.
- **The documentation builds without the compiled core.** The API reference is generated from docstrings by static
  analysis, so the site builds without compiling axionMultiPhysics.

## Dependencies and licensing

- Only permissively licensed libraries are linked into `libaxionmultiphysics`, `_core` and `axmp`: MFEM (BSD-3), hypre
  (Apache-2.0 or MIT), METIS (Apache-2.0), Eigen (MPL-2.0, unmodified headers), nlohmann/json (MIT), nanobind (BSD-3),
  the optional STRUMPACK (BSD) and `stb_image_write` (public domain or MIT). three.js (MIT) is vendored unmodified
  and checksummed.
- gmsh is GPL. It runs as a separate program, `axmp-mesher`, that exchanges files with the library, so the library
  and the Python module stay BSD-licensed. The wheels do not contain gmsh: the `mesh` extra installs gmsh's own
  wheel, which the mesher loads at run time.
- CHOLMOD's supernodal solver (GPL) and PARDISO are not used. The fluids module links nothing beyond the libraries
  above (MFEM, hypre, Eigen and the optional STRUMPACK); PETSc is not linked. The chemistry module links no SUNDIALS,
  PETSc or Cantera: they appear only as optional, out-of-band references in cross-checks.

## Builds

- **Wheels are sequential.** A wheel on PyPI cannot require a system MPI, so the wheels use a serial MFEM without
  hypre. MPI and hypre are used only by the 3D engine, the fluids module and the 3D current distribution of the
  chemistry module; a serial build compiles a stub whose 3D entry points raise an error that names the configuration
  and the install page. `AXMP_MPI=AUTO` follows MFEM's own configuration.
- **OpenMP is optional**, so macOS builds work without an OpenMP runtime; results with and without it agree to
  round-off.
- **GPU support is a build capability; `AXMP_DEVICE` is the run-time switch.** A CUDA build defaults to the CPU, so
  importing the package on a machine without a GPU cannot fail. Only the 3D engine uses a GPU, and only hypre runs
  there: MFEM stays on the host (its full assembly has no GPU path), which keeps every host-side access to MFEM
  vectors valid by construction. Host code that reads the structure of a hypre matrix finds the diagonal by its
  column, and eliminations never rely on stored zero rows, because hypre's GPU assembly drops them.

## Conventions

- **SI internally.** Every result also reports the natural Heaviside–Lorentz values (T and m) used in the
  axion-detector literature, with explicit conversion factors and unit-carrying keys.
- **Time convention e^{-iωt}** throughout the engines, the circuits and the multiports (Z = R − iωL). The Touchstone
  export conjugates element-wise into e^{+jωt}, the convention of network analysers, SPICE and scikit-rf; the
  conversion functions take a required `convention` argument, so a silent default cannot conjugate twice or never.
- **Signal coupling by reciprocity.** Φ_a = κ_a Ψ with Ψ = (1/I)∫A_I·B_lab d³x. The engine evaluates whichever form
  the available potentials allow (A_pick·B_lab for azimuthal pickups, A_lab·B_I for port pickups); the two are equal
  on all of space.
- **Every result carries diagnostics and at least one independent consistency check** (L_p from flux and from
  energy, Newton's third law over all bodies, Gauss's law over conductors, symmetry of matrices assembled without
  symmetrization). Solver failures, refused approximations and singular corner fields are warnings in the result,
  never silent.
- **Errors say what, where and how.** A message names the problem, the JSON path in the design and a hint, because
  agents read and act on them. Invalid input is refused rather than projected silently.
- **Findings that are not refusals** of an electromagnetic design live in `spec::Design::findings` (each an `Error`
  with a kind). The list holds `deferred` and `warning` findings only: a problem that makes the design invalid or
  unsolvable is thrown as a refusal, so `ok: true` of `validate` never sits beside an `error` element. The parser fills it and an engine appends to its own copy of the
  design; `spec::write_findings` writes it into the outputs (`validate`, `resolve`, results.json) only when it is not
  empty, so a design without findings keeps its outputs byte for byte. The `warnings` list is separate. Not yet written
  by the full-wave engine on an imported mesh (`fw2d.cpp`) or the cross-section engine (`xsec.cpp`), which write their own
  results.json; a later change that gives a parse-time finding to such designs must wire them.
- **Expressions use standard precedence.** In design expressions `^` binds tighter than unary minus and is
  right-associative, as Python's `**`, so `exp(-z^2/(2*s^2))` is a Gaussian. Number literals are strict (malformed
  and subnormal literals are errors), `min`/`max` reject NaN, and nesting is capped. The COMSOL exporter
  parenthesizes every operation, so COMSOL's own precedence rules do not matter.
- **Published benchmarks use public information only, with provenance.** Every dimension of a reproduced detector
  is recorded in `benchmarks/published/sources.json` with its source and marked "chosen" where the source does not
  fix it. Coupling conversions are derived identities, not fits. No reach curve is claimed where a needed input
  (a noise spectrum, a live time) is unpublished.

## Axisymmetric magnetoquasistatics

- **Two scalar problems.** Poloidal fields use ψ = rA_φ and toroidal fields G = rH_φ (the enclosed poloidal
  current over 2π). Both are scalar H1 problems on one engine: element weights ν/r, "master" degrees of freedom
  for floating bodies (superconductors for ψ, vacuum regions for G), and global constraints. The open boundary is an
  exact spherical-harmonic Dirichlet-to-Neumann map on a semicircle. The result is an exact open boundary, an exact
  treatment of superconductor topology and a symmetric positive definite system.
- **Sharp superconductor corners.** The surface field at a convex corner is singular. Results report the peak, its
  location, the detected corners and a "regular" peak that excludes three element sizes around them, and warn when
  the peak sits at a corner; cost caps use the regular peak.
- **Iron.** Static fields use the B–H law with Newton's method and an energy (Armijo) line search; a step in the
  round-off regime is accepted only if it reduces the residual. In a static toroidal field H = G/r is fixed by the
  linked currents, so B follows pointwise. RF problems use the secant permeability B/H of the static field, which is
  exact for RF fields perpendicular to the static field; parallel components would need the differential tensor.
  Both static engines evaluate the law at a quadrature point through one internal header,
  `cpp/src/magnetic_kernels.hpp` (flux, tangent, secant reluctivity, energy density), in each engine's own form: a
  vector and a matrix in 3D, scalars and projections on the basis curls in 2D, each with the |B| its call site
  computes, so the kernels reproduce the engines' former expressions bit for bit on the reference platform (x86-64
  without FMA; a compiler that fuses a multiplication and an addition within one expression, such as clang on arm64,
  may round the 2D residual differently in the last digit, because the kernel returns nu (B . b_i) and the caller
  subtracts the load). Their background branch (the law at
  B_bg + curl u, less nu_vac B_bg in the flux: the reduced-field form of a law in a background field) is tested on
  its own and not called by the engines yet.
- **Background fields on grids** are interpolated by bicubic Hermite polynomials in (r², z) with nodal derivatives
  from the field, so the interpolated field is continuous, divergence-free and third-order accurate.
- **Thin magnetic layers** (shields not meshed through their thickness) make A_φ two-valued across the layer; the
  jump is the excess flux the layer carries. A continuous-potential surface term would be a first-order perturbation
  that fails in the shielding regime μ_r d ≳ R, which is the regime the feature exists for. The normal-flux
  correction is taken per half strip, and meshes that would make the system indefinite are refused.
- **Forces.** The winding self-force is the force of the same mesh with that winding alone in vacuum (exact for linear
  problems by superposition); it is reported next to the raw integral and serves as its error bar. Distributed loads
  use the Maxwell traction on material bodies and the Lorentz density inside windings, where a surface integral
  would be a small difference of large tractions.
- **HTS critical state** uses a time-dependent A-formulation with a regularized E–J power law; screening currents
  are azimuthal, so the static field must be poloidal. The static and pickup solves keep the ideal Meissner model,
  so the analysis is opt-in and additive.
- **Shape sensitivities** use a discrete adjoint on a morphed mesh: exact for the discrete model and free of
  remeshing noise. Derivatives are total: parameters written as expressions of p move with p. Nonlinear iron and
  parameters that switch regions use finite differences with remeshing.
- **Linear algebra.** Eigen's simplicial LDLᵀ (AMD ordering, METIS for large systems) on the constraint-reduced
  system; the dense exterior map stays out of the factorization and enters by a Woodbury update. STRUMPACK, chosen
  for its BSD licence and its OpenMP multifrontal factorization without MPI, takes large systems when it is built
  in. Calls into STRUMPACK go through a guard, because the library keeps process-wide state that concurrent callers
  must coordinate; on versions the guard was not validated for, it serializes the calls and warns.

## 3D engine

- **MPI layout.** Every rank holds the serial mesh; METIS partitions it. Topology (bodies, cohomology and geometric
  cuts, ports, winding loops) is computed on the serial mesh identically on every rank and projected onto the
  partitioned spaces, so the code stays serial-simple and results do not depend on the rank count. Memory per rank
  grows with the mesh. Values prescribed on degrees of freedom (a body's background offset) are evaluated on every rank
  that holds the degree of freedom and restricted to true degrees of freedom by the owner's copy (R), never by summing
  the copies with Pᵀ: for Nédélec tetrahedra of order ≥ 2, P relates the two ranks' face degrees of freedom of a shared
  triangle by a 2×2 orientation block. Pᵀ is right for dual quantities (assembled right-hand sides).
- **Open boundary by an infinity shell.** A spherical shell is mapped onto the exterior out to infinity, with the
  mapped vacuum reluctivity as a tensor. A truncated sphere biased Ψ and W of a solenoid by about −0.44 % independently
  of the mesh; the map removes that bias at the cost of more AMS iterations.
- **Gauge and divergence cleaning.** The curl-curl operator carries a gauge mass scaled per element
  (ε_e = κ ν_e/h_e²), so its relative size is κ everywhere, independent of the mesh, the device and the shell
  radius; κ is calibrated between an accuracy bound and a round-off floor. Divergence cleaning removes the
  right-hand side's components along the discrete harmonic gradients of eliminated conductors, besides the usual
  gradients.
- **Every Krylov solve checks its true residual**, and a solve that reaches its iteration cap is reported: a
  breakdown that returns x = 0 after one iteration must not pass.
- **Curved elements.** Second-order geometry can invert next to thin curved features: gmsh's elastic optimizer runs
  first, its HighOrder optimizer when elements stay inverted, and any element still invalid is straightened locally.
- **Pickups.** The 3D azimuthal pickup keeps the sheath closed and prescribes the readout current around the axis,
  the exact 3D counterpart of the axisymmetric ideal slit; real slits fed by a port are available for studying the
  slit itself.
- **Adaptivity by remeshing**, not by nonconforming refinement: the geometry stays exact, the topology code needs no
  hanging nodes, and 2D and 3D share one path.
- **3D scenes** show a quarter cutaway with exact mesh slices on the two cut half-planes, without resampling.
- **Extra terms of the static problem (`OperatorTerms`, `model3d_impl.hpp`).** `run_once` keeps its operator, residual
  and energy code in lambdas; a feature that adds terms to the static problem registers an entry in
  `Model3D::Impl::operator_terms` instead of editing each of them. `add_operator(local, kind)` adds a matrix to the
  local matrix of a `ParBilinearForm` between `Assemble()` and `Finalize()`: at the linear operator `Kfull` (kind
  `linear`; it is also the energy norm's operator and the first `Kcur`), the solve cache (the kind of the reluctivity
  in force, which `set_nu_mat` sets; a Newton step hands it its tangent, assembled with the terms), the Newton tangent
  (`tangent`), the operator a Newton step's AMS hierarchy is built on under the preconditioner "secant"
  (`preconditioner`; never the operator of a solve), the initial guess's operator (`guess`: transparent iron or the
  linear guess), the tangent at the final state of the incremental inductances (`tangent`; it is also their `Kcur`)
  and the pickup's operator (`secant`, or `small_signal` for object-form laws). `add_residual(u, local)` adds to the
  flux form's local vector before `ParallelAssemble` (the residual, and at u = 0 the background's own load of a
  nonlinear design). `energy(u, mode)` returns the rank's share of the energy in each of the energy functional's five
  modes; the interaction potential Π_c adds it to its field part (mode 3 with a background, 1 without). Reactions (through `Kcur`) and the gauge-bias estimates (solves through the cache with the tangent's kind)
  inherit the terms. Every call is guarded by a non-empty list, so a design without such a feature calls nothing and
  touches no matrix or vector (adding a zero can turn -0.0 into +0.0 in printed JSON);
  a before/after harness in the development repository checks that every design gives the same bytes. The background load of linear
  magnetic regions (`background_load`) is not a site: a feature with a load from the background adds it there.
- **Thin surfaces (`thin_surface3d.{hpp,cpp}`; internal, no design key yet).** A magnetic layer much thinner than the
  mesh is a pair of boundary faces of a cracked mesh, with a linear form over the pairs (the jump of the tangential
  field and the normal terms). The serial mesh is cracked after it is loaded and refined, identically on every rank:
  each vertex of a cracked face gets one copy per class of the elements around it connected through faces that are not
  cracked (a rim vertex stays single; a junction line of n sheets gets n copies), and the copies are numbered right
  after their vertex, so every element keeps the relative order of its vertices, its edge and face orientations and
  its element map. Faces inside one superconducting region stay whole; curved nodes are copied element by element.
  MFEM identifies an edge by its two vertices, so an edge inside a surface whose two vertices keep one copy on both
  sides (both on the rim) cannot be split: the crack refuses it (`surface.underresolved`, with a location). METIS
  partitions the uncracked mesh (the cracked mesh's graph has no edge across a surface, and a min-cut would cut along
  it), then every group of elements linked by pairs moves to the rank of its lowest element; a rank left empty is
  filled deterministically or the run is refused (`surface.partition_failed`). The two faces of a pair are evaluated
  at coincident points (the "-" point from the vertex correspondence) with each side's DOF transformation applied to
  its trace shapes. Potentials single-valued across the surfaces have the gradient `G_tied = G_cracked E`, E the H1
  injection of the uncracked space assembled element by element with the owner's copy on the range side (the
  restriction; P^T would sum the copies of a shared DOF). Definiteness is checked in two stages: every element with a
  face on a surface is bounded on its own (lambda_max(K_K^+ N_K) < 1 for all of them proves the operator definite),
  and only when that fails, lambda_max of the pencil by Lanczos (refused at 0.95, warned above 0.5).
- **The preconditioner with thin surfaces.** hypre's AMS on the cracked mesh is not enough: a soft jump spring leaves
  the nearly free jumps of the field to AMS's nodal space, and the counts grow several-fold. A symmetric
  multiplicative correction around AMS (jump, AMS, jump) on the cracked gradients of the H1 functions of the "+"
  copies of the split unknowns, with one BoomerAMG V-cycle on G_j^T A G_j, and the gauge mass of elements on a surface
  scaled by 1 + h_e/(nu_e P_min,e) (without it PCG breaks down near (mu_r - 1) d/h = 4e-4), keep the counts within
  twice the uncracked count on a plate, a closed box shell and an open tube at (mu_r - 1) d/h from 0.04 to 4e3, and on
  a torus shell up to 40 (`cpp/tests/test_thin_surface3d_solver.cpp`: unit cube, h = 1/8, d = 0.005; 8 to 16
  iterations on one rank and 12 to 15 on four, against 8 and 11 to 12 uncracked). **Known limitation:** a surface with
  a handle at a very soft spring converges slowly. The torus shell at mu_r = 1e5 ((mu_r - 1) d/h = 4e3) takes 62 to 71
  iterations on one or four ranks, against 8 and 12 uncracked (AMS alone: 124 and 150). The excess belongs to the
  torus's two harmonic fields, curl-free fields that are not cracked gradients (one per independent loop of the
  surface), which neither the nodal space nor the jump space reaches; deflating them is the remedy, not implemented.
  In these nearly singular cases the count moves with round-off: the order of one sum changes it by one, and other
  builds and run environments of the same code give 62 to 71 on the torus and 9 to 16 on the closed shell at mu_r =
  1e5; the other counts do not move. The stiff regime, (mu_r - 1) d/h near 4e-4, converges with the gauge factor in 43
  to 70 iterations.

## Full wave

- **Axisymmetric first, both m = 0 families, exact exterior.** The readout is driven with I = 1 A; Ψ(ω) and
  Z = R − iωL(ω) both reduce to the magnetoquasistatic Ψ and L_p as ω → 0, so MQS results are a limit of the same
  outputs, not a separate model. The axisymmetric model prescribes a uniform azimuthal readout current: it is the
  uniform-feed limit, valid while the readout circumference is small compared with the wavelength. Slit and port
  self-resonances need the 3D solver.
- **TM0 uses H_φ split as H_MQS + H′.** Nédélec elements for (E_r, E_z) with the r weight produce spurious modes
  localized at the axis and were rejected. The scalar H_φ form is spectrally exact, and splitting off the MQS pickup
  field leaves a smooth O(ω²) correction, so accuracy is uniform down to the MQS limit. TE0 uses A_φ on the MQS
  space.
- **Sealed cavities keep zero RF flux**, imposed as one linear constraint per cavity, so the static cavity mode
  cannot resonate with a sweep.
- **The exterior is the exact outgoing Dirichlet-to-Neumann map** (spherical Hankel ratios). The reciprocity integral
  for Ψ(ω) extends to infinity; its exterior part is added exactly, since without it Ψ depends on the domain radius.
- **Complex symmetric LDLᵀ** without conjugation, with the symbolic analysis reused across a sweep, iterative
  refinement and a residual check that falls back to pivoting LU. Eigenmodes come from shift-invert Lanczos.
- **3D full wave** solves for a complex Nédélec field driven by the MQS port current distribution. The radiating
  exterior combines the infinity shell, capped by a perfect conductor, with an exact low-rank correction in vector
  spherical harmonics, which a Woodbury update carries into the block AMS preconditioner.
- **The error indicator is on by default**: every other output is identical with it on or off, and it typically
  costs a few percent of a frequency's solve. It is an indicator, not an estimator, and estimates that are not
  reliable are withheld.
- **The Gauss-law guard estimates and corrects by default** on the ungauged paths: the correction removes the gradient
  part of the error, which the low-frequency breakdown amplifies, and leaves the curl part. The tree-cotree gauge
  stays opt-in because it covers a narrow case (lowest-order elements, perfectly conducting boundaries, a real
  lossless operator).
- **Surface losses are perturbative, per port**, from the perfectly conducting structure's fields: one solve serves
  every R_s(f), material and temperature, and the MQS limit is exact. The tuned Q, ωL_eff/R_loss with
  L_eff = ½(X/ω + dX/dω), is the headline; Q_total is withheld where the solve's residual could move it. The
  surface-resistance models that supply R_s(f) are beta.
- **The adaptive sweep** fits a rational model (set-valued AAA) in a normalized frequency to Z and Ψ, uses dZ/dω as
  Hermite data only where the derivative is exact, and solves where the model is least certain. Self-resonances are
  classified poles of a converged sweep.
- **Passivity and reciprocity are reported, never repaired**: nothing is clipped, symmetrized or projected.

## Readout, scans and electrostatics

- **Readout circuits use full modified nodal analysis** (every element a current unknown), so mutual inductance,
  ideal transformers, sources and shorts share one stamp and the matrix is symmetric for every reciprocal network,
  a free run-time check. Noise is referred to a series EMF in the pickup branch, so every downstream statistic applies
  unchanged.
- **The circuit hands the scan (Ψ, L_eff, Q, T_eff, η_A).** L_eff is the reactance-slope inductance; passing it
  instead of L_p reproduces the (L_PU/L)² degradation of Chaudhuri et al. (arXiv:1803.01627) without changing the
  scan code. T_eff and η_A are defined so that the noise at resonance is reproduced exactly; `scan.finite_band` plans
  with the exact network noise where the single pole is not enough.
- **Circuit drawings are generated** from the circuit objects and checked by rebuilding the netlist from the drawing,
  so figures and API cannot drift apart.
- **Electrostatics** uses the H1 space of the MQS problems, conductors as master degrees of freedom with a prescribed
  potential or charge, and the exact Laplace exterior map including the monopole term, which lets net charge escape
  to infinity. The capacitance matrix is built from the reactions rather than symmetrized, so its asymmetry is a
  diagnostic. Lumped readout-gap estimates are reported as estimates; the self-resonance reference is the pole of
  L(ω) in a full-wave sweep.

## Mechanics and heat conduction

- **Displacement formulation** on the magnetostatic mesh's H1 space, without reduced integration, so ν = 0.5 is
  refused. Touching regions share nodes and are bonded; contact, sliding and gaps are out of scope.
- **Material data define the domains**: a region takes part when its material has a `mechanical` (`thermal`) block,
  which puts windings in the structure and keeps bores and gaps out; missing data produce a warning naming the regions.
- **Rigid axial modes are pinned, not penalized.** Each unsupported assembly keeps one axial translation, removed by
  pinning one degree of freedom and shifting to zero mean displacement. Force equilibrium is an exact identity of the
  discrete system and is reported as a round-off diagnostic.
- **k(T) by Picard iteration**, because the Kirchhoff transform is exact only within one material. A two-point table
  reproduces a linear law exactly, so the Kirchhoff solution is an independent reference for the nonlinear path.

## Meshing

- **gmsh runs in a separate program**, for licensing and for robustness: a crash in meshing does not take down the
  solver or the Python process.
- **Meshes are reproducible.** 3D meshing is single-threaded, because multi-threaded meshing was not reproducible
  and spoiled finite differences. The curved-mesh step runs in a process started with fixed inputs, because gmsh's
  second-order elements depended on allocator state (environment size, path lengths, address randomization). This is
  verified on Linux with glibc; reproducibility on other platforms is not guaranteed.

## Cavity haloscopes and SRF cavities (beta)

- **The cavity** is the connected non-conducting region containing a given interior point; an open cavity is an
  error. Losses are perturbative on the lossless mode; TE wall currents come from a consistent-flux recovery, which
  converges like the eigenvalue, with the pointwise value kept as an independent check.
- **Q0 is never silently incomplete**: lossless walls are warned unless explicitly allowed, with one rule for the
  axisymmetric, cross-section and 3D solvers, so the same design reports the same quantities in each.
- **Cross-section cavities** are a separate symmetry (`"xsec"`), not a cavity option, because they change the
  geometric space of every shape and the engine.
- **Surface resistance**: the anomalous skin effect is evaluated from the exact Reuter–Sondheimer integrals, not a
  fit; magnetoresistance is refused in combination with anomalous, BCS or flux-flow models rather than combined
  approximately.
- **SRF wall peaks** are the maximum along the meridian of the m = 0 wall field on the exact wall contour. In 3D the
  peak comes from a least-squares fit near the maximum, since single-point maxima measure the azimuthal scatter of
  the discrete solution.

## COMSOL bridges

- **Export** writes COMSOL's own `.mphtxt` mesh with named selections, so a cross-check needs no add-on module; the
  Java model is a convenience for editing geometry, and STEP is written by `axmp-mesher` (gmsh stays isolated).
- **Import** (beta) solves on COMSOL's stored mesh by default (the only way to reproduce a COMSOL result to discretization
  accuracy without COMSOL's CAD kernel), fits curved boundaries to recover second-order geometry, and reports how
  every COMSOL feature was mapped. A replay route rebuilds the geometry for editing. Neither needs a COMSOL
  installation.

## Fluids (beta)

- **A separate library** on top of `libaxionmultiphysics`, built only with MPI, with Taylor–Hood pairs (P2/P1, Q2/Q1)
  for inf-sup stability.
- **A general sparse LU.** The symmetric solver of the EM engines is not valid for Oseen and Newton Jacobians, so the
  fluids module has its own LU interface over Eigen and STRUMPACK. Matching keeps saddle-point pivots nonzero but does
  not make the factorization accurate, so every solve runs residual-checked iterative refinement and throws, on every
  rank, when the target is missed.
- **Its own nonlinear driver** (a Stokes start, Picard steps, Newton with an Armijo line search on a discrete
  dual-norm merit, continuation and pseudo-transient continuation) instead of MFEM's Newton solver, which measures
  and stops on its own residual norm. The same driver serves Navier–Stokes and Boussinesq convection.
- **Transient Navier–Stokes** uses its own variable-step BDF1/BDF2 with error control: the velocity–pressure system
  is an index-2 DAE that general ODE/DAE libraries do not serve directly.

## Chemistry (beta)

- **Own stiff integrators** (variable-order BDF, an L-stable ESDIRK pair) with step control, dense output and event
  location. MFEM's time integrators have no BDF, error estimator or DAE interface, and one-step methods keep restarts
  after discontinuities simple.
- **Chemical equilibrium is an index-1 DAE** in reaction-invariant form, with consistent initialization by Newton.

## Looking ahead

Directions that the code does not cover yet: adjoint sensitivities for nonlinear iron, 3D designs and full-wave
quantities; the HTS critical state in 3D and with a background field driving magnetic regions; for the fluids module,
design-document, mesher, viewer and MCP integration, multi-rank scalar transport, Boussinesq convection and MHD,
transient Boussinesq and MHD, and preconditioned iterative solvers for Navier–Stokes; for chemistry, species
transport and coupling to flow; cavity coupling through off-axis probes and loops. Quench simulation,
procurement-grade cost estimates and native Windows support are out of scope.

## Shared time stepping

`cpp/src/transient_control.hpp` (namespace `axmp::transient`) holds the parts of a transient analysis that do not need
a finite-element engine, so that every transient solver steps, accounts for energy and writes results the same way. It
is header only, internal (not installed) and depends on the standard library and nlohmann/json only. Units are seconds,
joules and watts; nothing in it converts units. Its unit test, `cpp/tests/test_transient_control.cpp`, checks each part
against references that do not come from the header (closed forms, exact solutions of circuits, a zip reader written
in the test), and `tests/test_transient_control_npz.py` reads the archives back with NumPy.

- **BDF coefficients and the error estimate.** `Bdf::euler()` and `Bdf::bdf2(rho)` give the variable-step rate
  `(alpha (x_{n+1} - x_n) - beta (x_n - x_{n-1})) / dt` with `rho = dt / dt_prev`. The local error is estimated from a
  predictor: `estimator_theta` gives the factor `theta` in `e = theta (x_{n+1} - x_pred)` (`dt/(2 dt + dt_prev)` at
  first order, `E_c/(E_c + E_p)` at second) and `predictor_weights` the polynomial predictor.
- **Waveforms.** `Waveform` is a constant, a piecewise-linear table or a function of time, with declared break times
  only (the header never wraps time around a period). Integrals are exact for tables and use three-point
  Gauss-Legendre between declared breaks for functions.
- **The controller.** `Controller` proposes each step (`next()`) and is told the outcome (`accept`, `reject`,
  `newton_failed`). Steps end exactly on breaks, saved times and the end time. A remaining distance below two steps is
  split evenly, so no step shorter than half the proposal arises from the step length itself; stop points closer
  together than that are honoured as given. After the start and after every step that ends on a break, the first step
  is backward Euler measured against two half steps (`Reference::half_steps`, `theta = 2`) and the second is backward
  Euler against a linear predictor; from the third step BDF2 is used. In adaptive mode the step ratio is capped at 2:
  a proposal never exceeds twice the previous step, and a step that snaps onto a stop point exceeds it by at most a
  relative 1e-9. In the fixed-step modes (`steps`: the grid k t_end/N, exactly N steps without stop points in between;
  `step_s`: steps of that length from the last stop point; `steps_s`: the listed ends) a step longer than twice the
  previous one restarts the order (backward Euler, then the two-Euler start rule), so no BDF2 step exceeds the cap in
  any mode. A rejection shrinks the step by a factor between 0.25 and 0.9, and growth is limited to a factor 2. The
  default minimum step scales with the smallest gap between stop points, and a given minimum step is capped at a
  thousandth of it. The run stops with a named `StopReason` (`step_underflow`, `rejection_limit`, `newton_failed`).
  A replay of an adaptive run through `steps_s` reproduces every accepted step bitwise.
- **The energy ledger.** `Ledger` accumulates work and dissipation per channel. Order-1 steps use the end-point rule
  and order-2 steps the trapezoid rule on increments, so the balance holds to round-off at every step; the largest
  relative step residual, the cumulative numerical dissipation of backward Euler and the energy defect are reported.
  Fractions are relative to the largest of the work, the stored-energy change and the dissipation.
- **Series and `.npz`.** `Series` is a table of named columns (dot-separated paths become nested JSON), with an exact
  row cap by decimation (the first and last rows and every row flagged `keep` are always kept; cumulative channels are
  sub-sampled, never averaged), peaks over all rows, and JSON output. `write_npz` writes a deterministic stored zip of
  `.npy` members (no compression, no zip64, fixed 1980 time stamps), which NumPy reads directly.
