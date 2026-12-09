# Running the tests

axionMultiPhysics has two test suites: C++ unit tests run by CTest, and the pytest suite in `tests/`. Most physics tests
compare a solve with a closed-form solution, a manufactured solution, an independent solver or a published result;
the [validation pages](../validation/index.md) describe what each comparison checks.

## C++ unit tests

```bash
ctest --test-dir build --output-on-failure
```

They cover the expression parser, mesh quality and topology checks, the open-boundary maps, the sparse solvers and
STRUMPACK threading, the scan and surface-resistance models, the renderer, the rational fit of the adaptive sweep, and
the C++ parts of the fluids (MPI builds) and chemistry modules.

## The compatibility gate

`tests/g0/` records what an electromagnetic design observes (messages, exit statuses, mesher inputs, meshes, results) and
compares each build with the record: see [G0](g0.md).

## The pytest suite

```bash
python -m pytest -q tests                        # the default suite
python -m pytest -q tests/test_cavity.py -k tm010   # one file, tests matching a name
```

The package must be importable: installed, or a source checkout with `PYTHONPATH=python` after a CMake build
([Building from source](building.md)). Tests that need something the build or the machine does not have skip with a
reason: the 3D engine (wheels and sequential builds), the fluids module (MPI builds), an optional package such as
`schemdraw`, or an external data file.

Environment variables select the heavier tests:

| variable | adds |
|---|---|
| `AXMP_MPI=1` | tests that start several MPI ranks (up to 16, so the allocation needs 16 slots) |
| `AXMP_MPI_SLOTS=<n>` | the MPI slots the multi-rank tests may use, where a test reads it (`tests/_mpi_launch.py` `slots()`; default `$SLURM_NTASKS` in a SLURM job, else no limit): a case that needs more ranks is skipped and says so |
| `AXMP_SLOW=1` | the slow 3D tests: quantitative 3D cross-checks, convergence studies, large full-wave cases |
| `AXMP_TRANSPORT=<path>` | the tests marked `px_transport` (`tests/test_transport_hello.py` and the linkage test of `tests/test_process_rule.py`): the path of an `axmp-transport` built with `-DAXMP_BUILD_TRANSPORT=ON` against a Geant4 with its data sets. Without it they skip; set to something that is not an executable file, they fail. The gate of the development cluster runs them |
| `AXIONMULTIPHYSICS_BROWSER_TESTS=1` | a headless rendering smoke test of the viewer (needs Firefox) |

`tests/test_gpu.py` runs only with a CUDA build and a visible GPU. The full suite (`AXMP_SLOW=1 AXMP_MPI=1`) takes
many hours: in a measured run (an MPI build with the serial STRUMPACK, 8 threads per test, 16 tests running side
by side on one 128-core node, which inflates the times somewhat), the per-test times added up to 11 hours, of which
`tests/test_fullwave3d_distributed_port.py` alone took 2 h 47 min and seven other files 20-95 minutes each. Split the
test files over several jobs when the time limit is shorter.

Multi-rank tests start their ranks the way `Design.solve` does (`tests/_mpi_launch.py`): `$AXMP_MPI_LAUNCHER` if set,
else `srun` inside a SLURM job, else `mpirun`, else `mpiexec`. From inside an `srun` step set
`AXMP_MPI_LAUNCHER="srun --overlap"`.

## The quick subset

`tests/premerge.txt` lists a curated subset of the suite, one pytest node ID per line, that represents every test file
and every engine and solver path: a quick check before merging a branch, in about 30 minutes on one node with 16
tasks of 8 threads (with `AXMP_SLOW=1 AXMP_MPI=1`). `scripts/premerge_tests.py` keeps the list honest:

```bash
python scripts/premerge_tests.py check    # seconds: every listed test exists, every test file is listed or excluded
python scripts/premerge_tests.py run      # check, then run the listed tests (sets AXMP_SLOW=1 and AXMP_MPI=1)
```

`run` fails if any test fails, and also if a test named on its own line is skipped: a skipped test covers nothing.
When you add a test file, give it a fast representative in the list or an `exclude` line that says why; when you
rename or remove a test, update the list.

## On a cluster

`scripts/slurm/tests_premerge.slurm` (the quick subset) and `scripts/slurm/tests.slurm` (the whole suite) are example
SLURM jobs. Add your site's account, partition and QoS on the command line:

```bash
sbatch [-A ACCOUNT] [--partition=P] [--qos=Q] scripts/slurm/tests_premerge.slurm
sbatch [-A ACCOUNT] [--partition=P] [--qos=Q] --export=ALL,AXMP_SLOW=1 scripts/slurm/tests.slurm
```

Both run `ctest` first and take `AXMP_BUILD_DIR`, `AXMP_PYTHONPATH`, `AXMP_PYTHON` and `AXMP_ENV_HOOK` to select the
build, the package and the site setup; the header of each script lists the details. Both also set
`SLURM_EXPORT_ENV=ALL`: some sites start `srun` steps with `NONE`, which drops the `AXMP_*` and `OMP_*` variables from
the ranks, so do the same in your own batch scripts that call `srun`.

## Continuous integration

`.github/workflows/ci.yml` runs on every pull request and push to `main`:

| job | what it builds and runs |
|---|---|
| `linux-sequential` | the wheel configuration (serial MFEM, no MPI): `ctest` and the pytest suite without the 3D engine |
| `macos-sequential` | the install guide's macOS prerequisites and sequential build as written, then `pytest` and `ctest` |
| `linux-mpi` | OpenMPI and OpenBLAS with the MPI dependency stack: `ctest`, the 3D tests of the quick subset, the fluids and chemistry tests and a 3D solve on two ranks |
| `packaging` | the file-based packaging tests and an sdist check |

Weekly and on demand, `linux-mpi` runs the whole suite instead, and a macOS MPI build follows the guide. Changes that
touch only documentation run nothing there; the documentation workflow builds the site with `mkdocs build --strict`
([Documentation and figures](docs.md)).

## Writing tests

- **Compare with something independent**: a closed form, a manufactured solution, a second formulation, a published
  number. Say in the test where the reference comes from.
- **3D tests skip without the 3D engine.** A file that builds 3D designs carries
  `pytestmark = pytest.mark.skipif(not axmp.build_info()["engine_3d"], reason=...)` or a per-test guard;
  `premerge_tests.py check` and `tests/test_packaging.py` fail on a 3D file without it. Tests of beta modules skip when
  their module is absent.
- **Slow cases** go behind `AXMP_SLOW`, multi-rank cases behind `AXMP_MPI`.
- **Reference data** that a test reads is generated by a script in `benchmarks/`, never edited by hand; regenerate the
  record when the computation changes.
- **Test hooks** (environment variables read by the engines for tests only, refused when their value is unknown, before
  meshing): `AXMP_TEST_AXI_FACTORIZATION_FAILURE=1` (every factorization of the axisymmetric static solve reports a
  failure), and `AXMP_TEST_NEWTON_FAULT` for the static Newton solves of both engines (`cpp/src/newton_fault.hpp`):
  `merit_sign` (every merit evaluation of the line search and of the directional-derivative check returns its
  negative, as a law whose energy does not integrate its H would mislead it: the search collapses and the check
  fails), `linear_solve:<k>` (the linear solve of Newton iteration k of the first stage reports a failure; k = 0 in
  the axisymmetric engine with its default start is the first factorization, which raises), `nonfinite:<k>` (k >= 1:
  the residual at the start of Newton iteration k of the first stage is NaN), `collapse:<k>` (k >= 0: the line search
  of Newton iteration k of the first stage finds no step, the merit left consistent), and, 3D with
  `solver.static.linear` only, `ascent:<k>` (k >= 0: the direction of the first step solve of Newton iteration k of
  the first stage is negated before the descent check, a stand-in for a Krylov result that is no descent direction;
  a repeated solve is not negated) and `lagged_solve:<k>` (k >= 0: the step solve of Newton iteration k of the first
  stage reports a failure when its AMS hierarchy was kept from an earlier step; the repeat on a new hierarchy is not
  failed), and, 3D with inexact steps, `inexact_cap:<n>` (n >= 1: every step solve of the inexact run may take at
  most n Krylov iterations and fails, a real failed solve with its warning and residual, when it does not reach its
  tolerance within them; the fallback's fixed-tolerance run is not capped). A solve under the hook carries
  the warning "test hook AXMP_TEST_NEWTON_FAULT='<value>' is active". They make the reasons of
  `static.nonlinear.reason` deterministic (tests/test_newton_robustness.py, tests/test_newton_robustness_3d.py), and
  the descent check, the repeat of a lagged solve and the fallback (tests/test_newton_cost_3d.py).
