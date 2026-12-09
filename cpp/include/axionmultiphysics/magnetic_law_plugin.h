/* The C interface of magnetic-law plug-ins, version 1.
 *
 * A plug-in is a shared library that supplies a magnetic constitutive law in the B-driven direction: H(B), its
 * tangent dH/dB and its energy density w(B) = int_0^B H . dB. A solve loads it only when the user enables plug-ins
 * explicitly (`axmp solve --allow-plugins`, `Design.solve(allow_plugins=True)`); validation, `resolve`, meshing and the
 * MCP server never load one. The design names the library and the law's parameters:
 *
 *     "bh": {"law": "plugin", "library": "/path/to/liblaw.so", "parameters": {"mu_r": 1000, "B_sat_T": 1.5}}
 *
 * The library exports one function, `axmp_magnetic_law_v1_entry`, which returns a pointer to a descriptor of static
 * storage duration (`axmp_magnetic_law_v1`). The host reads the descriptor once, creates one instance per material
 * from the design's parameters, checks the law on a fixed sample before the solve (finite values, the tangent against
 * differences of H, the energy against differences of w, the symmetry of the tangent where it is declared, the
 * admissibility 0 < dH/dB <= 1/mu0 in every direction, and, when the solve runs several threads, the thread-safety
 * declaration) and refuses a law that fails with the measured defect.
 *
 * Rules of the boundary:
 *   - Every struct that crosses it begins with its size in bytes, as the writer of the struct knows it. Members are
 *     only ever appended to a struct of version 1. A reader never reads past the size it is given; a reader that knows
 *     more members than the writer treats the missing ones as zero or NULL. The host copies at the boundary: it never
 *     passes its own C++ objects, and it never keeps a pointer that the plug-in returned, other than the descriptor
 *     and its strings.
 *   - Every function returns 0 on success and any other value on failure. After a failure the host ignores the outputs
 *     and treats the evaluation as non-finite: at load the law is refused, during a solve the solve ends with the reason
 *     law_not_finite. A function must not throw, longjmp or terminate the process.
 *   - Units are SI: B in T, H in A/m, dH/dB in A/(m T), energy densities in J/m^3. mu0 = 1.25663706212e-6 H/m.
 *   - create and destroy are called from one thread at a time. The evaluation functions are called concurrently (on one
 *     instance or on several instances of the library) only when the descriptor declares AXMP_LAW_THREAD_SAFE; a law
 *     that does not is refused by a solve that runs more than one OpenMP thread (run it with OMP_NUM_THREADS=1), and
 *     otherwise evaluated by one thread at a time over all the instances of its library.
 *   - The library stays loaded while any law created from it is in use, on every MPI rank of the solve.
 */
#ifndef AXIONMULTIPHYSICS_MAGNETIC_LAW_PLUGIN_H
#define AXIONMULTIPHYSICS_MAGNETIC_LAW_PLUGIN_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The version of this interface, and the name of the function a library of this version exports. */
#define AXMP_MAGNETIC_LAW_ABI_VERSION 1u
#define AXMP_MAGNETIC_LAW_V1_ENTRY "axmp_magnetic_law_v1_entry"

/* Declarations of a law: the bits of axmp_magnetic_law_v1.flags. No other bit may be set. */
#define AXMP_LAW_THREAD_SAFE 1u       /* the evaluation functions may run on several threads at once, on one instance */
#define AXMP_LAW_SYMMETRIC_TANGENT 2u /* dH/dB is symmetric and w is a potential of H (an energy merit exists) */
#define AXMP_LAW_ISOTROPIC 4u         /* H = nu(|B|) B: the law is given by evaluate_isotropic */

/* What an evaluation computes (the `want` mask); the parts not asked for are not read by the host. */
#define AXMP_LAW_WANT_H 1u
#define AXMP_LAW_WANT_TANGENT 2u
#define AXMP_LAW_WANT_ENERGY 4u
#define AXMP_LAW_WANT_ALL 7u

/* The parameters of one material's law, from the design's "parameters" object. The host holds the object with its keys
   sorted by name (bytewise): `json` is that object re-serialized, and the numeric members come in that order. Look a
   parameter up by its name. A number that does not fit a double arrives as infinity. */
typedef struct axmp_law_parameters_v1 {
  size_t size;              /* sizeof(axmp_law_parameters_v1) as the host knows it */
  const char* json;         /* the "parameters" object as JSON text (UTF-8, NUL-terminated, keys sorted); "{}" when none */
  size_t count;             /* the number of its members whose values are JSON numbers */
  const char* const* names; /* their names, sorted by name (bytewise) */
  const double* values;     /* their values */
} axmp_law_parameters_v1;

/* Where and in what condition the law is evaluated. Read only; valid during the call only. */
typedef struct axmp_law_context_v1 {
  size_t size;          /* sizeof(axmp_law_context_v1) as the host knows it */
  double T_K;           /* the temperature at the point, K; NaN: the law's own */
  const double* frame;  /* 9 numbers, row-major R: material components = R * (caller's components); NULL: none */
  const double* strain; /* 6 numbers; NULL: none (no law reads a strain in version 1) */
  const void* state;    /* reserved for law state: NULL in version 1 */
} axmp_law_context_v1;

/* One point of the law in the B-driven direction. The host sets `size` and `extrapolated` (0) before the call. */
typedef struct axmp_magnetic_law_point_v1 {
  size_t size;      /* sizeof(axmp_magnetic_law_point_v1) as the host knows it; the plug-in writes only members within it */
  double H[3];      /* A/m */
  double dHdB[9];   /* A/(m T), row-major: dHdB[3 * i + j] = dH_i / dB_j */
  double w;         /* J/m^3: the energy density int_0^B H . dB */
  int extrapolated; /* nonzero: B is beyond the law's data (its continuation was used) */
} axmp_magnetic_law_point_v1;

/* One point of the law in the H-driven direction (the reserved entry evaluate_H). */
typedef struct axmp_magnetic_colaw_point_v1 {
  size_t size;      /* sizeof this struct as the caller knows it */
  double B[3];      /* T */
  double dBdH[9];   /* T m/A, row-major */
  double wco;       /* J/m^3: H . B - w(B) */
  int extrapolated, converged, evaluations;
} axmp_magnetic_colaw_point_v1;

/* The descriptor a plug-in returns from axmp_magnetic_law_v1_entry. Static storage; the host never writes it. */
typedef struct axmp_magnetic_law_v1 {
  size_t size;          /* sizeof(axmp_magnetic_law_v1) as the plug-in was compiled; at least
                           AXMP_MAGNETIC_LAW_V1_CORE_SIZE */
  unsigned abi_version; /* AXMP_MAGNETIC_LAW_ABI_VERSION */
  unsigned flags;       /* AXMP_LAW_* declarations */
  const char* name;     /* the law's name, for reports; not NULL */
  const char* version;  /* the plug-in's own version, for reports; may be NULL */

  /* Makes one instance from the parameters. *B_max_T is INFINITY on entry; the plug-in may set it to the end of the
     law's data (> 0), beyond which the law is its continuation. On failure, writes a NUL-terminated message of at
     most message_size bytes and returns nonzero. */
  int (*create)(const axmp_law_parameters_v1* parameters, void** instance, double* B_max_T, char* message,
                size_t message_size);
  void (*destroy)(void* instance);

  /* The law at B (T, the caller's orthonormal components; in the axisymmetric engine (r, z, phi)). Bnorm: |B| as the
     caller computes it. Required unless AXMP_LAW_ISOTROPIC is declared. out does not alias B. */
  int (*evaluate)(const void* instance, const double B[3], double Bnorm, const axmp_law_context_v1* context,
                  unsigned want, axmp_magnetic_law_point_v1* out);
  /* The scalar law at |B| = B >= 0: out[0] = H(B), out[1] = dH/dB(B), out[2] = w(B), the parts asked for in want.
     Required with AXMP_LAW_ISOTROPIC and NULL without it. The vector law is then H = (H(|B|) / |B|) B, as for the
     built-in laws, and `evaluate` (if given) must agree with it. */
  int (*evaluate_isotropic)(const void* instance, double B, unsigned want, double out[3]);

  /* ---- The members below are read only when `size` covers them; a plug-in compiled before they existed has them
     zero or NULL. ---- */

  /* Nonzero declares that H . B - w(B) is a co-energy: needs AXMP_LAW_SYMMETRIC_TANGENT and state_size 0. */
  int coenergy;
  /* Law state per point, in doubles; 0: none. Version 1 defines no law state: such a law loads and is checked, and
     every engine refuses it until law state exists. */
  size_t state_size;
  /* The law in the H-driven direction, or NULL (the host then inverts evaluate). Reserved: version 1 hosts check its
     presence and do not call it. */
  int (*evaluate_H)(const void* instance, const double H[3], double Hnorm, const axmp_law_context_v1* context,
                    unsigned want, double rtol, int max_steps, const double* B_guess,
                    axmp_magnetic_colaw_point_v1* out);
  /* Reserved for the entries of law state (commit and its companions): NULL. */
  void* reserved[4];
} axmp_magnetic_law_v1;

/* The size of a descriptor without the members that are read only when `size` covers them. */
#define AXMP_MAGNETIC_LAW_V1_CORE_SIZE offsetof(axmp_magnetic_law_v1, coenergy)

/* The type of the exported entry. */
typedef const axmp_magnetic_law_v1* (*axmp_magnetic_law_v1_entry_fn)(void);

#if defined(_WIN32)
#define AXMP_PLUGIN_EXPORT __declspec(dllexport)
#else
#define AXMP_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
}
#endif

#endif /* AXIONMULTIPHYSICS_MAGNETIC_LAW_PLUGIN_H */
