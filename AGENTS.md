# AGENTS.md

Instructions for AI coding agents, and for the people who work with them, on axionMultiPhysics. Two audiences:

- **Part A**: agents that change axionMultiPhysics (code, tests, documentation);
- **Part B**: agents that use axionMultiPhysics to design or evaluate axion dark-matter detectors.

axionMultiPhysics is developed with Claude Code. `CLAUDE.md` points Claude Code to this file; other agents read it
directly. Human contributors follow the same rules.

## Part A: developing axionMultiPhysics

### Repository map

| path | contents |
|---|---|
| `cpp/include/axionmultiphysics/`, `cpp/src/` | the C++17 library `libaxionmultiphysics` (namespace `axmp`) |
| `cpp/src/fluids/`, `cpp/src/numerics/transport/` | fluids library and scalar-transport operator (beta; MPI builds only) |
| `cpp/src/chem/` | chemistry module (beta) and its C++ unit tests |
| `cpp/apps/` | the `axmp` command line and `axmp-mesher`, the separate program that links gmsh |
| `cpp/python/`, `cpp/src/*/python/` | nanobind bindings of the Python module `axionmultiphysics._core` |
| `cpp/tests/` | C++ unit tests (ctest) |
| `python/axionmultiphysics/` | Python package: builder API, templates, results, readout and scan tools, viewer server, MCP server |
| `viewer/` | three.js viewer, copied into the package; `viewer/vendor/` is the unmodified three.js release |
| `benchmarks/` | validation drivers and the lean reference records that tests and docs read |
| `tests/` | pytest suites; `tests/premerge.txt` is the quick pre-merge subset |
| `examples/` | executed notebooks (`notebook_quickstart`, `lumped_element_demo`, `mechanics_thermal_demo`, `squid_chain_demo`, `cavity_demo`, `srf_demo`, `fluids_demo`, `chemistry_demo`) and example designs |
| `docs/` | documentation site (MkDocs); `docs/developer/` holds the developer guide |
| `scripts/` | dependency builds, `env.sh`, docs tooling, example SLURM scripts |
| `tools/` | optional manufactured-solution and cross-code reference generators (NGSolve, FEniCSx) for the fluids checks |
| `third_party/`, `docker/` | dependency checksums; container recipes of the tested source builds |

### Architecture

`libaxionmultiphysics` holds units and constants, design parsing and validation (`spec`, with the expression evaluator),
the meshing driver (it runs `axmp-mesher` as an external program and exchanges files with it), the axisymmetric engine
(`axi_*`: magnetostatics in ψ = rA_φ and G = rH_φ, full wave, electrostatics, HTS critical state, elasticity, heat
conduction, torsion), the 3D H(curl) engine (`model3d*`; MPI builds only, a serial build compiles `model3d_nompi.cpp`,
whose entry points raise an error), cavity eigenmodes, materials and surface resistance, post-processing (energies,
inductances, couplings, forces, surface fields), signal and scan statistics, cost models, shape sensitivities (`morph`
mesh velocity, `adjoint` discrete adjoint), the rational fit of the adaptive sweep, scene export for the viewer and a
software rasterizer for PNG snapshots. `axionmultiphysics._core` exposes it to Python, with the submodules `_core.chem`
(every build) and `_core._fluids` (MPI builds). The Python package adds the builder API (`Design`, templates),
`Results`, readout circuits and multiports, scan and reach tools, the cavity, SRF, SQUID and COMSOL modules, the Jupyter
widget, the live viewer server and the MCP server. Readout networks, haloscope sensitivity, SQUID chains and the COMSOL
bridges are pure Python; field solves are C++. The rationale behind these choices is in
`docs/developer/design_notes.md`.

### Build

Prerequisites per platform are in `docs/guides/install.md`; every CMake option is in `docs/install.md`.
`scripts/env.sh` puts the dependency prefix on the search paths and loads nothing; for site setup (`module load`
lines) point `AXMP_ENV_HOOK` at a file of your own.

```bash
python3 -m venv .venv && source .venv/bin/activate      # Python >= 3.10
pip install "scikit-build-core>=0.9" "nanobind>=2.0" numpy
bash scripts/fetch_deps.sh          # pinned sources, checked against third_party/SHA256SUMS.txt
bash scripts/build_deps.sh          # METIS, hypre, MFEM (MPI) into third_party/install
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build                 # also writes python/axionmultiphysics/_core*.so for PYTHONPATH=python
pip install --no-build-isolation -e ".[notebook,plots,draw,mcp,test]"   # no `mesh`: this build meshes with the SDK
python -c "import axionmultiphysics as axmp; print(axmp.build_info())"   # mpi, engine_3d, fluids, openmp, ...
```

The sequential build (the wheel configuration: no MPI, no 3D engine, no fluids) is
`bash scripts/build_deps_wheel.sh` followed by
`AXIONMULTIPHYSICS_DEPS=$PWD/third_party/install-seq pip install ".[all,test]"`. Compile in a job allocation on a
cluster, not on a login node.

### Tests

```bash
ctest --test-dir build --output-on-failure      # C++ unit tests
python -m pytest -q tests                       # default suite: no slow tests, no multi-rank tests
AXMP_SLOW=1 python -m pytest -q tests            # adds the slow tests (3D solves, long sweeps)
AXMP_MPI=1 python -m pytest -q tests             # adds the tests that start several MPI ranks
```

- Multi-rank tests start their ranks with `srun` inside a SLURM allocation, else `mpirun` or `mpiexec`
  (`tests/_mpi_launch.py`). `AXMP_MPI_LAUNCHER` overrides the choice, for example `srun --overlap` inside an `srun`
  step or `srun --mpi=pmix` for an MPI that needs it.
- In batch scripts that use `srun`, `export SLURM_EXPORT_ENV=ALL`: some sites default to `NONE`, and the ranks then
  start without `OMP_NUM_THREADS`, `AXMP_MESHER` or `LD_LIBRARY_PATH`.
- The full suite (`AXMP_SLOW=1 AXMP_MPI=1`) takes hours and needs 16 MPI tasks, because one test runs on 16 ranks.
  `scripts/slurm/tests.slurm` is an example batch script; add your site's account, partition and QoS on the
  `sbatch` command line.
- `.github/workflows/ci.yml` lists what runs on each pull request (sequential Linux and macOS builds, an MPI build
  with the 3D, fluids and chemistry tests) and what runs weekly.
- **The compatibility gate G0** (`tests/g0/`, [docs/developer/g0.md](docs/developer/g0.md)) records what an existing
  design observes (messages, exit statuses, mesher inputs, meshes, results) and compares every build with the record.
  Its byte-level tier is pinned to one platform, one node type of the development cluster, where every merge runs it;
  the hosted runners are compared at the text and physics tiers. A change that makes it fail is wrong unless the change
  of behaviour is intended: fix the change, not the record.
- **A G0 baseline changes only through a separate commit** that says what behaviour changed and why, where it was
  recorded, and holds the files as `tests/g0/g0.py` wrote them (the reference platform is recorded in a batch job on a
  node of the pinned type; a hosted platform by a `record` dispatch of `.github/workflows/g0.yml`). Nothing under
  `tests/g0/baseline/` or `tests/g0/spread/`, nor `tests/g0/tolerances.json` or `tests/g0/pending.json`, is edited by
  hand.

#### Quick subset and full suite

- **Quick subset.** `tests/premerge.txt` names pytest node IDs, one per line, chosen so that every engine and solver
  path has a representative and the whole list runs in about half an hour on one node.
  `python scripts/premerge_tests.py run` sets `AXMP_SLOW=1` and `AXMP_MPI=1`, runs the list and fails on any failure
  or on a listed test that was skipped; `scripts/slurm/tests_premerge.slurm` is an example batch script.
- **Before a pull request**, run the default suite, and the quick subset when the change touches a solver or the
  physics. If it touches a path that only the full suite checks (the quantitative 3D cross-checks, the background
  studies, the distributed full-wave ports, the radiating source), run those test files too. CI then runs its
  pull-request jobs; the full suite remains the complete check, run before a release.
- **Keeping the list current.** `python scripts/premerge_tests.py check` (seconds; it needs an importable
  `axionmultiphysics`) fails when a listed test no longer exists, or when a file `tests/test_*.py` is neither listed nor
  excluded; `run` also fails when a listed test is skipped. A new test file needs a fast representative in the list
  or an `exclude` line that says why; a renamed or removed test is renamed or removed in the list too; a new engine
  or solver path needs at least one representative. Swap tests rather than grow the list.

#### Adding tests

- A test file that builds or solves 3D designs skips without the 3D engine:
  `pytestmark = pytest.mark.skipif(not axmp.build_info()["engine_3d"], reason=...)` (or a per-test guard).
  `premerge_tests.py check` and `tests/test_packaging.py` fail on a 3D test file without it.
- A test of a beta module skips when the module is not built: `pytest.importorskip("axionmultiphysics.fluids", exc_type=ImportError)`.
- Slow tests check `AXMP_SLOW`, multi-rank tests `AXMP_MPI`.
- Compare with an independent reference (closed form, manufactured solution, independent code, published result)
  and justify the tolerance. Do not loosen a tolerance to make a test pass without understanding the change.

### Conventions

- SI internally. Natural (Heaviside–Lorentz, T and m) values are reported next to the SI ones with explicit
  conversion, and result keys carry their units (`L_p_H`, `Psi_SI_H_T_m2`, `Psi_natural_T_m3`).
- Time-harmonic quantities use e^{-iωt} (Z = R − iωL). Exports for engineering tools (Touchstone) are converted to
  e^{+jωt} at the export boundary only.
- The signal coupling is Ψ = (1/I)∫A_I·B_lab d³x and Φ_a = κ_a Ψ; the scan requirement is 𝓕 = Ψ⁴/L_p² ≥ 𝓕_req
  (`docs/physics/scan_and_signal.md`).
- Every result carries diagnostics (mesh size and order, DOFs, solver residuals, Newton history) and at least one
  independent consistency check (for example L_p from flux and from energy, Newton's third law over all bodies).
  Non-convergence, refused approximations and sharp-corner peaks appear in `warnings`, never silently.
- Prefer exact formulations over penalties: constraints by elimination, Dirichlet-to-Neumann boundaries,
  high-order curved elements. Refuse invalid input instead of projecting it silently.
- Error messages say what is wrong, where in the design (its JSON path) and how to fix it (a `Hint:`). Agents read
  them.

### Scientific honesty

- Scientific correctness over favourable results. Distinguish validated results, approximations and open issues.
- Report convergence (order 2 against order 3, or a finer mesh) before quoting a number.
- Never hand-edit generated numbers. Reference records in `benchmarks/` are regenerated by their scripts; a record
  that carries a source fingerprint is regenerated, not patched.
- Label approximations and their validity range in code, results and docs.
- A capability without validation evidence is labelled **beta** in its docstring, its warnings and its docs.

### Documentation

- A change to behaviour or API updates, in the same pull request: the docstrings (the API reference is generated
  from them), the user-guide page under `docs/guides/`, the physics or validation page if the numerics changed,
  `llms.txt`, and the "Unreleased" section of `CHANGELOG.md`.
- `pip install -r docs/requirements.txt && mkdocs build --strict` must pass.
- Notebooks in `examples/` are executed by the release build (`scripts/docs/execute_notebooks.py`); their outputs
  contain no absolute paths, user or host names, or timings. New figures come from scripts in the repository.

### Code comments

Present tense; explain what the code does and why (the physics, the numerics, a non-obvious invariant); cite the
published source of a formula or benchmark. No history ("was", "used to"), no review, task or milestone IDs, no
dates, no people, no branch names.

### Dependencies

- Only permissively licensed libraries are linked: MFEM, hypre, METIS, Eigen (unmodified headers), nlohmann/json,
  nanobind, the optional STRUMPACK, and the vendored `stb_image_write.h` (`cpp/third_party/`).
- gmsh is GPL. It is used only by `axmp-mesher`, a separate program; `libaxionmultiphysics`, `_core` and `axmp` never
  link it, and the wheels do not redistribute it (the `mesh` extra installs gmsh's own wheel).
- three.js (MIT) is vendored unmodified in `viewer/vendor/`; its checksums are in `viewer/vendor/README.md` and
  checked by `tests/test_viewer.py`.
- The process rule for particle transport and event generation:
  `libaxionmultiphysics`, `_core` and `axmp` link only permissively licensed code. Geant4, whose builds always
  contain LGPL-3 CLHEP, is used only by `axmp-transport`. Pythia (GPL) is used only by the generator process, which
  links and imports nothing of axionMultiPhysics. Geant4 and Pythia never run in one process. All of them exchange
  files. The package never imports `pythia8mc`, `pythia8` or a Geant4 binding in its own process. The wheels contain
  no Geant4, CLHEP or Pythia code. No GPL or LGPL code is copied into the repository. `tests/test_process_rule.py`
  enforces it.
- `axmp-transport` and any other Geant4 application of ours are written from Geant4's API documentation. Geant4's
  example files carry the Geant4 Software License header, so none is copied, even in part.
- No container image that contains Geant4 is published without a licence review; `docker/` holds recipes only.
- A new dependency needs a compatible licence, a pinned version, a checksum in `third_party/SHA256SUMS.txt` and a
  line in the install docs.

## Part B: using axionMultiPhysics to design detectors

### Start

- **MCP**: when the `axionmultiphysics` server is available (`.mcp.json` in this repository, `docs/guides/mcp.md`), call
  `axionmultiphysics_guide` first; it explains the workflow, units and conventions.
- **Python**: `import axionmultiphysics as axmp` in the environment where axionMultiPhysics is installed.
  `axmp.build_info()` says whether this build has the 3D engine (`engine_3d`) and the fluids module (`fluids`).
- `llms.txt` is the shortest map of the API; `docs/design_format.md` lists everything a design can contain. In Claude
  Code, the `axionmultiphysics-design` skill (`.claude/skills/axionmultiphysics-design/`) summarizes this part.

### Workflow

1. Start from a template (`axmp.templates()`: toroid, solenoid, core) or write a design document. Geometry is
   axisymmetric in (r, z) unless `"symmetry": "3d"`.
2. `d.validate()`; an error names the JSON path and gives a hint: fix exactly that.
3. `res = d.solve(workdir=...)`; read `res.summary()`, then `res.data["warnings"]` and `res.data["checks"]`.
4. Look at the result: `res.png(view="section")` (open the PNG and inspect it), `res.export_html()`.
5. Check convergence: solve again at order 3 (MCP: `solve_design(name, order=3)`) or on a finer mesh, and quote
   only digits that do not change.
6. Interpret: 𝓕/𝓕_req per benchmark (the built-in benchmarks are illustrative presets), the amplitude scale needed,
   peak fields at the requirement, conductor margins, the reach curve. The cost metric compares designs; it is not a construction estimate.
7. Explore: `d.set(...)` and re-solve, sweeps, shape sensitivities (adjoint, axisymmetric designs with linear
   materials) and optimization (gradient-based, global differential evolution, derivative-free Powell).

### Capability map

| task | Python | MCP tools | status |
|---|---|---|---|
| lumped-element detectors, axisymmetric magnetoquasistatics | `axmp.template`, `Design.solve` | `create_design`, `solve_design`, `render_design` | |
| 3D designs | `"symmetry": "3d"`, `axionmultiphysics.convert.to_3d` | `make_3d` | MPI build |
| full wave beyond MQS, adaptive sweep, Touchstone | design `fullwave` section, `Results.write_touchstone` | `set_fullwave`, `export_touchstone` | 3D: MPI build; 3D current ports validated; prescribed sources, imposed background, PML, error indicator, Gauss-law guard, adaptive sweep, tree-cotree solve, 3D eigenmodes, closed RF-only models, energy/field-export/reactive-load diagnostics and surface-resistance models: beta |
| nonlinear magnetic materials (kind `soft_magnetic`): B-H laws, materials in a background field, small-signal permeability, magnetic forces (`docs/guides/magnetic_materials.md`) | material `"bh": {"law": ...}`, `Design.material_report`, `axionmultiphysics.bh` | `material_report`, `put_design`, `solve_design` | 3D: MPI build; general background kinds: beta; plug-in laws are not loaded by the MCP server |
| HTS critical state, conductor margins | design `hts`, `conductors` | `set_hts`, `list_conductors` | |
| electrostatics, mechanics and heat conduction | design `electrostatics`, `mechanics`, `thermal` | `put_design` | 3D: MPI build |
| readout circuits, scans, reach | `axionmultiphysics.circuit`, `axionmultiphysics.scan`, `axionmultiphysics.multiport` | `requirement`; `solve_design` reports each benchmark | |
| multi-band and multipole scans | `axionmultiphysics.multipole` | none | beta |
| parameter sweeps, sensitivities, optimization | `Design.set`, `Results.sensitivities`, `axmp.optimize` | `sweep`, `sensitivities`, `optimize_design`, `optimize_global`, `optimize` | |
| cavity haloscopes | `axionmultiphysics.cavity`, `cavity_xsec`, `cavity_track`, `haloscope`, `haloscope_presets` | `create_cavity`, `cavity_scan`, `cavity_presets`, `cavity_preset_limit` | beta |
| SRF heterodyne cavities | `axionmultiphysics.srf`, `axionmultiphysics.heterodyne` | `srf_design`, `srf_mode_pair` | beta |
| dc SQUID readout chains | `axionmultiphysics.squid` | `squid_chain`, `squid_reach` | beta |
| torsional dynamics | `Results.torsion`, `axionmultiphysics.torsion_waveguide` | none | beta |
| COMSOL export and import | `axionmultiphysics.comsol`, `axmp.import_comsol` | `export_comsol`, `inspect_comsol`, `import_comsol` | import: beta |
| cavity coupling through a coaxial probe | `axionmultiphysics.cavity_coupling` | none | beta |
| incompressible flow, scalar transport, Boussinesq | `axionmultiphysics.fluids`, `axionmultiphysics.transport` | none | beta, MPI build |
| electrochemistry and kinetics | `axionmultiphysics.chem` | none | beta; 3D needs an MPI build |
| model documents (fluids, heat, electrochemistry, coupled physics): catalogue, validation, named boundaries and 2D meshes | `axmp.physics`, `Design.explain`, `Design.patch`, `axmp.mesh`; `axmp physics`, `explain`, `patch`, `boundaries`, `mesh` | none | beta; a model document cannot be solved yet |
| export to Geant4 and particle transport | `Results.export_field_map`, `axionmultiphysics.fieldmap`, `Design.export_gdml`, `axionmultiphysics.solids`, `axionmultiphysics.particles` | none | beta; `axmp-transport` is a separate Geant4 program, built on request (`-DAXMP_BUILD_TRANSPORT=ON`) |

### Honesty rules

- Report mesh convergence before quoting numbers.
- Say when a result depends on a sharp corner (field singularities; use fillets and the "regular" peak) or on an
  idealization (perfect Meissner response, an assigned Q, the uniform-feed limit of the axisymmetric full-wave
  model).
- Results of beta modules are labelled beta when you report them.
- Never claim a design is feasible beyond what was computed.

### Where conventions live

`docs/physics/scan_and_signal.md` (signal, noise, optimal scan, 𝓕_req), `docs/design_format.md` (the design
document and its results), `docs/guides/` (one page per workflow), `docs/validation/` (what each capability was
checked against).
