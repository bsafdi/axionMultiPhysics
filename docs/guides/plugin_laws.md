# Plug-in magnetic laws

A plug-in law is a magnetic constitutive law of a soft-magnetic material, H(B), that you write in C (or any language
with a C interface), compile into a shared library, and name in a design:

```json
"materials": {
  "core": {"kind": "soft_magnetic",
           "bh": {"law": "plugin", "library": "plugins/libmy_law.so",
                  "parameters": {"Js_T": 1.8, "mu_r": 5000},
                  "sha256": "<64 hexadecimal digits, optional>", "source": "optional text"}}
}
```

The engines then evaluate your law wherever they evaluate a built-in one: the 2D and 3D static Newton solves, a
background field, the static toroidal field, the RF pickup problems at the static field, forces, energies and the scene.
Before any engine sees it, the law is **checked at load** on a fixed sample, and refused with the measured defect if it
is wrong.

## Who loads a plug-in

Loading a shared library runs its code. A plug-in is therefore loaded only by a solve that enables plug-ins
explicitly:

- `axmp solve design.json --allow-plugins`, or
- `Design.solve(..., allow_plugins=True)` in Python (with `mpi_ranks > 1` the flag is passed to the launched
  `axmp solve`).

Without the switch the solve is refused before anything is meshed, with the code **`law.plugin_not_allowed`** at the
law. No environment variable enables plug-ins. Every other entry point that solves (`axmp scan`, `sweep`,
`sensitivities`, `optimize`, the Python sweeps and `global_optimize`) refuses such a design, and **the MCP server never
loads a plug-in**: its tools refuse a design that names one (`law.plugin_not_allowed`), whether written through them or
found in the workspace, unless the server was started with its own command-line option `--accept-plugin-designs`
(which no tool and no design can set); then `put_design` and `material_report` take such a design and `solve_design`
is still refused. `axmp validate`, `axmp resolve`, `axmp mesh` and `axmp material` read the plug-in object and load
nothing:
`validate` lists a `deferred` finding with the code `law.plugin_refused` (whether the library loads is decided at the
solve), `resolve` and `material_report` show `{"law": "plugin", "library": ..., "parameters": ..., "status": "deferred"}`,
and the material's `mu_r` is unknown there (`resolve` prints the given value or `null`).

`"sha256"` pins the library. The solve reads the library file **once**, into a sealed in-memory copy (a Linux memfd
whose seals forbid every later write; where that is unavailable, a private copy in a new directory only you can enter),
computes the SHA-256 of those bytes, refuses a pin they do not match (check `sha256`, with `expected` and `found`)
**before anything opens them**, and then loads that copy. So the bytes the dynamic loader maps are exactly the bytes
hashed, whatever happens to the file meanwhile, and every solve with a plug-in records their digest in
`results.plugins` (below). The pin covers the plug-in's own file, not the libraries it needs (its `DT_NEEDED` entries,
which the dynamic loader finds on its search path); since the copy is loaded from `/proc/self/fd`, an `$ORIGIN` in the
plug-in's run path does not name its directory: link such dependencies with an absolute run path or install them on
the loader's path.

A relative `library` path is resolved against the working directory of the solve. A 3D solve on several MPI ranks
loads the library on every rank; a library missing on one node, or a law that fails on one rank, refuses the solve on
all ranks with that rank's message.

## The C interface

Compile against the header that ships with the package:

```bash
INC=$(python -c 'import axionmultiphysics as a; print(a.plugin_include_dir())')
cc -std=c11 -O2 -fPIC -shared -fvisibility=hidden -I"$INC" -o libmy_law.so my_law.c -lm
```

The header, `axionmultiphysics/magnetic_law_plugin.h`, is the normative text of interface version 1. In short:

- The library exports one function, `const axmp_magnetic_law_v1* axmp_magnetic_law_v1_entry(void)` (mark it
  `AXMP_PLUGIN_EXPORT`), returning a descriptor of static storage duration.
- **The descriptor** `axmp_magnetic_law_v1`: `size` (`sizeof(axmp_magnetic_law_v1)` as you compile it),
  `abi_version` (1), `flags`, `name`, `version` (may be NULL), `create`, `destroy`, and the evaluation entries
  `evaluate` (the vector law) and `evaluate_isotropic` (the scalar law).
- **Flags** (no other bit): `AXMP_LAW_THREAD_SAFE` (the evaluation functions may run on several threads at once, on one
  instance), `AXMP_LAW_SYMMETRIC_TANGENT` (dH/dB is symmetric and w is a potential of H), `AXMP_LAW_ISOTROPIC` (H =
  (H(|B|)/|B|) B, given by `evaluate_isotropic`, which is then required; an isotropic law also declares a symmetric
  tangent).
- **Units:** SI. B in T, H in A/m, dH/dB in A/(m T), the energy density w(B) = int_0^B H . dB in J/m^3; mu0 =
  1.25663706212e-6 H/m.
- **Calls.** Every function returns 0 on success; any other value is a failure. `create(parameters, &instance,
  &B_max_T, message, message_size)` makes one instance per material from the design's `parameters` (the object as
  JSON text in `parameters->json`, and its numeric members as `names` and `values`, in the order of the keys as the host
  holds the object: sorted by name). On failure write a message (it is passed on in the refusal). `*B_max_T` is
  INFINITY on entry; set it to the end of your law's data (> 0) when the law beyond it is a continuation: a converged
  field beyond it is then reported as `law.extrapolated`, as for a built-in table. `evaluate_isotropic(instance, B,
  want, out)` writes `out[0] = H(B)`, `out[1] = dH/dB(B)`, `out[2] = w(B)` for the parts asked for in the mask `want`
  (`AXMP_LAW_WANT_H`, `_TANGENT`, `_ENERGY`). `evaluate(instance, B[3], Bnorm, context, want, point)` writes `H[3]`,
  `dHdB[9]` (row-major, `dHdB[3 i + j] = dH_i / dB_j`), `w` and `extrapolated`.
- **The boundary.** Every struct begins with its size, set by its writer. The host copies your descriptor (never past
  your `size`) and passes fresh version-1 context and point structs to every call; it never passes its own C++ objects
  and never keeps a pointer you return, other than the descriptor and its strings. A failure status during a solve is
  NaN to the engine (below). Functions must not throw, `longjmp` or terminate the process.
- **Reserved slot.** Behind the core of the descriptor (`AXMP_MAGNETIC_LAW_V1_CORE_SIZE`) come, read only when your
  `size` covers them: `coenergy` (a declaration that H . B - w is a co-energy), `state_size` (law state, in doubles),
  `evaluate_H` (the law in the H-driven direction; this version checks its presence and never calls it) and
  `reserved[4]` (NULL). A descriptor compiled before they existed is read without them; members are only ever
  appended.

### A complete example

An isotropic law with saturation polarization `Js_T` and initial relative permeability `mu_r`: H = (B - J(B))/mu0,
J = Js tanh(k B), k = (mu_r - 1)/(mu_r Js), written so that no difference of nearly equal numbers loses the small terms
at low field (the load-time energy check finds such losses).

```c
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "axionmultiphysics/magnetic_law_plugin.h"

static const double mu0 = 1.25663706212e-6;

typedef struct {
  double Js, k, a; /* a = 1 - Js k = 1 / mu_r */
} law_t;

static int law_create(const axmp_law_parameters_v1* p, void** instance, double* B_max_T, char* message, size_t n) {
  double Js = 1.8, mu_r = 5000.0;
  (void)B_max_T; /* a closed form: no data end */
  for (size_t i = 0; i < p->count; ++i) {
    if (strcmp(p->names[i], "Js_T") == 0) Js = p->values[i];
    else if (strcmp(p->names[i], "mu_r") == 0) mu_r = p->values[i];
    else {
      snprintf(message, n, "unknown parameter '%s' (Js_T, mu_r)", p->names[i]);
      return 1;
    }
  }
  if (!(Js > 0.0 && mu_r > 1.0)) {
    snprintf(message, n, "Js_T must be > 0 and mu_r > 1");
    return 2;
  }
  law_t* L = malloc(sizeof *L);
  if (!L) return 3;
  L->Js = Js;
  L->k = (mu_r - 1.0) / (mu_r * Js);
  L->a = 1.0 / mu_r;
  *instance = L;
  return 0;
}

static void law_destroy(void* instance) { free(instance); }

/* x - tanh x and x^2/2 - ln cosh x, without cancellation */
static void parts(double x, double* xmt, double* x2mlc) {
  const double ax = fabs(x);
  if (ax < 0.01) {
    const double x2 = x * x;
    *xmt = x * x2 * (1.0 / 3 - x2 * (2.0 / 15 - x2 * (17.0 / 315)));
    *x2mlc = x2 * x2 * (1.0 / 12 - x2 * (1.0 / 45 - x2 * (17.0 / 2520)));
  } else {
    *xmt = x - tanh(x);
    const double lncosh = ax < 1.0 ? log1p(2.0 * sinh(0.5 * x) * sinh(0.5 * x)) : ax + log1p(exp(-2.0 * ax)) - log(2.0);
    *x2mlc = 0.5 * x * x - lncosh;
  }
}

static int law_evaluate_isotropic(const void* instance, double B, unsigned want, double out[3]) {
  const law_t* L = (const law_t*)instance;
  const double x = L->k * B, t = tanh(x);
  double xmt, x2mlc;
  parts(x, &xmt, &x2mlc);
  if (want & AXMP_LAW_WANT_H) out[0] = (L->a * B + L->Js * xmt) / mu0;
  if (want & AXMP_LAW_WANT_TANGENT) out[1] = (L->a + L->Js * L->k * t * t) / mu0;
  if (want & AXMP_LAW_WANT_ENERGY) out[2] = (0.5 * L->a * B * B + L->Js / L->k * x2mlc) / mu0;
  return 0;
}

static const axmp_magnetic_law_v1 descriptor = {
    sizeof(axmp_magnetic_law_v1), AXMP_MAGNETIC_LAW_ABI_VERSION,
    AXMP_LAW_THREAD_SAFE | AXMP_LAW_SYMMETRIC_TANGENT | AXMP_LAW_ISOTROPIC,
    "tanh polarization (example)", "1",
    law_create, law_destroy, NULL, law_evaluate_isotropic,
    0, 0, NULL, {NULL, NULL, NULL, NULL}};

AXMP_PLUGIN_EXPORT const axmp_magnetic_law_v1* axmp_magnetic_law_v1_entry(void) { return &descriptor; }
```

`H = (a B + Js (x - tanh x)) / mu0` is `(B - Js tanh(kB)) / mu0` rearranged (with `a = 1 - Js k`), and `w` is its
integral, `(a B^2/2 + (Js/k)(x^2/2 - ln cosh x)) / mu0`. This law loads with measured defects of the tangent and the
energy below 1e-8 (tolerance 1e-6).

## The checks at load

The host evaluates the law on a fixed sample before the solve: |B| = 0 and 1e-6 T x 10^(k/25), k = 0, 1, ..., up to the
first value at or above max(100 T, 4 B_max_T) (202 values for 100 T); an isotropic law through its scalar entry, any
other at 13 fixed directions, each point also perturbed along the three axes. Every load-time evaluation asks for all
parts (`want` = 7); the engines never do. The first failing check refuses the law with the code
**`law.plugin_refused`**, `details.check` naming it, the library, the law's name, and the measured defect:

| check | rule | tolerance and why |
|---|---|---|
| `open`, `sha256`, `entry`, `descriptor`, `descriptor_size`, `abi_version`, `declarations`, `reserved`, `create`, `range` | the file is readable (and its SHA-256 the pinned one), opens, exports the entry; the descriptor is at least the core, of version 1, its declarations consistent (a name; create and destroy; no unknown flag; the scalar entry exactly with isotropy; an evaluation entry; isotropic implies a symmetric tangent; a co-energy needs a symmetric tangent and no state), the reserved entries NULL; `create` succeeds and returns an instance; `B_max_T > 0` | exact |
| `finite` | every output finite and every status 0 at every sample and perturbed point | details `row`, `B_norm_T`, `status` |
| `zero` | an isotropic law has H(0) = 0 and w(0) = 0; any law w(0) = 0 | 1e-12 of the vacuum values at 1 T: a closed form gives 0 exactly |
| `isotropic_consistency` | an isotropic law that also gives `evaluate`: the vector entry against H = (H(\|B\|)/\|B\|) B, the tangent and w of the scalar entry, 13 directions | 1e-12 relative: the composition is exact arithmetic |
| `tangent` | dH/dB against differences of H: central differences at steps of 1e-3 to 1e-7 of \|B\|, one-sided at steps up to 1e-5 of \|B\|, the best of them, after a round-off allowance of 8 eps of the values differenced, relative to dH/dB (vectors: per axis, relative to the Frobenius norm of the tangent) | **1e-6**: a defect of relative size e measures e (1e-5 measures 9.96e-6); a smooth law whose H carries a few 1e-12 of rounding measures at most 1.5e-8; a kink at a sample point passes on its one-sided difference |
| `symmetry` | a law declared symmetric that is not isotropic: \|\|K - K^T\|\| / \|\|K\|\| | 1e-12: a symmetric formula is symmetric to a few eps |
| `energy` | a law declared symmetric: differences of w against H, as for the tangent | **1e-6**, as the tangent; skipped (and said so) for a tangent declared not symmetric |
| `admissibility` | isotropic: 0 < dH/dB <= 1/mu0 and H strictly increasing over the sample; others: the eigenvalues of the symmetric part of dH/dB in (0, 1/mu0] | 1e-12 above 1/mu0 for the rounding of an eigenvalue exactly at 1/mu0. Details: the first failing `row`, `dHdB` or `eigenvalues`, `limit`, `count` |
| `thread_safety` | with more than one OpenMP thread, a law that does not declare `AXMP_LAW_THREAD_SAFE` is refused (`declared` false, `threads`); a law that declares it is evaluated from min(threads, 4) threads at once over the whole sample, every value compared bit for bit with the serial pass | a pure function gives the same bits; a law with shared mutable state is very likely caught (the pass cannot prove thread safety) |

**Threads.** The engines evaluate laws from several OpenMP threads at once in at least seven places (the 2D assembly,
the static toroidal field's energy, the RF problems, the coupling and peak-field loops, the scene and field-map
loops), so the rule is decided once, at load, from the solve's thread count: a law without `AXMP_LAW_THREAD_SAFE` is
refused when the solve may run more than one thread, with the hint to run with `OMP_NUM_THREADS=1`; on one thread it
loads, and every evaluation of it, by the solve or later (a scene or a sample of the results made at another thread
count), is made by one thread at a time. The lock is the library's, not the instance's: the laws of two materials
created from one library (whose static state they may share) are never evaluated at once either. Declare the flag
only for a law whose evaluation functions are pure functions of their arguments (no static or instance state written
during an evaluation). The concurrent pass at load evaluates
the whole sample from several threads and compares the bits: a law with shared mutable state is very likely caught,
but the pass cannot prove thread safety.

## During the solve

- **What the engines take in this version:** isotropic laws (`AXMP_LAW_ISOTROPIC`). A plug-in that is not isotropic,
  declares a tangent that is not symmetric, or declares law state loads and is checked (so you learn whether it is
  correct), and the engine then refuses it with `route.not_implemented` (`details.feature`: `isotropic`,
  `symmetric_tangent`, `state_size`) before meshing.
- **An object law.** A plug-in takes the keys every object law has for its pickup problems: `small_signal`
  (`{"model": "differential"}` by default, `"secant"`, or `"reversible"` with measured data) and `curve`
  (`"unknown"` by default, `"anhysteretic"`, `"initial"`, `"normal"`), with the same meaning and the same warning
  (`law.small_signal_unmodelled`); its saturation polarization (for the bias threshold of that warning and the scene's
  `M_over_Msat`) is the largest B - mu0 H on its load-time sample.
- **The material's `mu_r`** is the law's initial relative permeability, 1/(mu0 dH/dB(0)), as for every object law; a
  `mu_r` given beside the law is checked at the solve (more than 10 % apart: `law.initial_slope_mismatch` at
  `/materials/<m>/mu_r`) and replaced.
- **Beyond the sample.** The checks cover |B| up to 100 T (or 4 `B_max_T`). A law that is not finite beyond (or returns
  a failure status there) gives NaN to the engine: a Newton solve that reaches such a field ends with the reason
  `law_not_finite`, the static toroidal field's secant iteration too, and the results are written from the last finite
  state and marked `"status": "not_converged"` (`axmp solve` exits with status 3). Outputs that evaluate the law at
  that state are null (the list is under `static.nonlinear.reason` in the design format). A law whose energy does not
  integrate its H beyond the sample makes the line search collapse (`line_search_collapsed`).
- **The record.** `results.plugins` lists, for each material with a plug-in law, `material` and the law's report:
  `library` (absolute), `sha256`, `name`, `version`, `abi_version`, `descriptor_size`, `flags`, `coenergy`,
  `state_size`, `evaluate_H`, `parameters`, `B_max_T` (null for none), `J_saturation_T` (the largest B - mu0 H(B) on
  the sample, for the scene's `M_over_Msat`) and `checks` with every measured defect and its tolerance. Designs
  without plug-ins have no such key.
- The library stays loaded while the law is in use and is closed after the solve; one `create` and one `destroy` per
  material and process.

## Refusals at a glance

| code | when |
|---|---|
| `law.plugin_not_allowed` | a solve without `--allow-plugins` / `allow_plugins=True`; any other solving entry point; the MCP server; the cross-section and imported-mesh full-wave solvers, which do not load plug-ins |
| `law.plugin_refused` | a load-time check failed (`details.check`); also listed by `validate` as a `deferred` finding |
| `route.not_implemented` | the law loaded but the engines cannot use it yet (`details.feature`) |
| `law.initial_slope_mismatch` | a material `mu_r` more than 10 % from the law's initial permeability |

Grammar errors of the plug-in object (a missing or empty `library`, `parameters` that is not an object, a `sha256`
that is not 64 hexadecimal digits, an unknown key) are the parser's messages at their JSON pointers; `B`, `H` and
`B_sat` beside an object `bh` are `law.not_applicable`, and a plug-in cannot be a member of a temperature family or
the base of an effective curve.
