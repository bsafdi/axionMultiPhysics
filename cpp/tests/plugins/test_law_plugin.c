/* A magnetic-law plug-in for the tests of the plug-in interface (cpp/tests/test_magnetic_law_plugin.cpp,
 * tests/test_magnetic_law_plugins.py). It is not a law to use.
 *
 * One source, compiled into one library per line of variants.txt: the macros choose the descriptor (declarations,
 * entries, size, version), the design's parameters choose the law and the defects planted in it.
 *
 * Laws:
 *   - the knee law (LAW_ANISO 0): H = B / (mu0 mu_r) up to B_sat, then slope 1/mu0, written operation for operation as
 *     the built-in knee law (cpp/src/materials.cpp, KneeBH), and its vector form composed as the built-in isotropic laws
 *     compose theirs (BHLaw::evaluate: H = B nu(|B|), dH/dB = nu I then + 2 dnu/d(B^2) B B^T, w = w(|B|)), so that a
 *     solve with this plug-in can be compared bit for bit with one with the built-in law;
 *   - with the parameter smooth_Js_T > 0, a smooth law in place of the knee: H = (B - J(B)) / mu0 with
 *     J = Js tanh(k B), k = sharpness (mu_r - 1) / (mu_r Js), w = (B^2 / 2 - (Js / k) ln cosh(k B)) / mu0, evaluated
 *     without cancellation; dH/dB lies in (0, 1/mu0] for sharpness <= 1 and mu_r >= 1 (initial relative permeability
 *     mu_r / (mu_r - sharpness (mu_r - 1)));
 *   - a linear tensor law (LAW_ANISO 1 or 2): H = nu0 (S + K) B, w = nu0 B.S B / 2, nu0 = 1/mu0, S symmetric (the
 *     parameters s11 ... s23), K antisymmetric (k12, k13, k23; zero for LAW_ANISO 2).
 *
 * Parameters (all numbers; an unknown name makes create fail): mu_r (1000), B_sat_T (2), B_max_T (the declared end of
 * the data; infinite), and the planted defects, each off unless given:
 *   jacobian_scale       dH/dB multiplied by this (the tangent alone)
 *   energy_scale         w multiplied by this (the energy alone)
 *   slope_above_T, slope_factor    beyond slope_above_T the law continues with dH/dB = slope_factor / mu0 (consistent
 *                        H and w): 1.5 is below vacuum, a negative factor is not monotone
 *   H0_A_m               a constant added to H (and H0 B to w): H(0) != 0
 *   flat_above_T         beyond it H is constant (dH/dB = 0; consistent w): not admissible
 *   energy_factor_above_T, energy_factor    beyond it w = w(T) + energy_factor (w(B) - w(T)): w no longer integrates H
 *   vector_scale         H of the vector entry (evaluate) multiplied by this: the two entries of an isotropic law disagree
 *   nan_from_T, nan_to_T       H, dH/dB and w are NaN for |B| in [from, to]
 *   tangent_nan_from_T   dH/dB alone is NaN for |B| >= it (H and w finite: a residual that stays finite)
 *   energy_nan_from_T    w alone is NaN for |B| >= it (H and dH/dB finite)
 *   status_from_T, status_to_T the evaluation functions return 1 (failure) for |B| in [from, to]
 *   fail_create          create fails with a message
 *   fail_create_on_rank  create fails on the MPI rank of this number only (from the launcher's environment)
 *   racy                 the law is perturbed (H times 1 + 1e-6) while another evaluation is in progress, and the first
 *                        evaluation on each thread waits up to 200 ms for another to start: a law that wrongly declares
 *                        thread safety, caught by any concurrent evaluation
 *   rendezvous           the first engine evaluation (want other than all parts) on each thread waits up to 200 ms for
 *                        another engine evaluation to start: the concurrency of a threaded region is then observed
 * Every evaluation checks the sizes of the host's structs (the context and the point must be the version-1 structs of
 * the header; a host that passed its own C++ objects would fail here) and fails on a mismatch.
 *
 * Observations, for the tests: with AXMP_TEST_LAW_MARKER naming a file, the library appends one line on load
 * ("load <pid>"), on create ("create <pid> <n>"), on destroy ("destroy <pid> <n> key=value ...", the counters below) and
 * on unload ("unload <pid>"). axmp_test_law_stats() returns the same counters. Engine evaluations are those whose want
 * is not AXMP_LAW_WANT_ALL (the host's load-time checks ask for all parts).
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "axionmultiphysics/magnetic_law_plugin.h"

#ifndef LAW_FLAGS
#define LAW_FLAGS (AXMP_LAW_THREAD_SAFE | AXMP_LAW_SYMMETRIC_TANGENT | AXMP_LAW_ISOTROPIC)
#endif
#ifndef LAW_SCALAR /* evaluate_isotropic given */
#define LAW_SCALAR 1
#endif
#ifndef LAW_VECTOR /* evaluate given */
#define LAW_VECTOR 1
#endif
#ifndef LAW_ANISO /* 0: the knee; 1: tensor with an antisymmetric part; 2: symmetric tensor */
#define LAW_ANISO 0
#endif
#ifndef DESC_SIZE_MODE /* 0: the header's size; 1: the core only (junk beyond it); 2: larger; 3: smaller than the core */
#define DESC_SIZE_MODE 0
#endif
#ifndef DESC_VERSION
#define DESC_VERSION AXMP_MAGNETIC_LAW_ABI_VERSION
#endif
#ifndef DESC_RESERVED
#define DESC_RESERVED 0
#endif
#ifndef DESC_COENERGY
#define DESC_COENERGY 0
#endif
#ifndef DESC_STATE
#define DESC_STATE 0
#endif
#ifndef DESC_HSLOT
#define DESC_HSLOT 0
#endif

static const double mu0 = 1.25663706212e-6; /* the value of axmp::units::mu0 */

/* ------------------------------------------------------------------------------------------------ observations */
static atomic_llong n_eval, n_engine_eval, n_hslot, n_context_bad, n_point_bad, n_create, n_destroy;
static atomic_int inside, inside_engine, max_conc, max_conc_engine, n_threads, n_threads_engine;
static _Thread_local int t_seen, t_seen_engine, t_waited, t_waited_engine;

static void marker(const char* fmt, long long a, const char* tail) {
  const char* path = getenv("AXMP_TEST_LAW_MARKER");
  if (!path || !*path) return;
  FILE* f = fopen(path, "a");
  if (!f) return;
  fprintf(f, fmt, (long long)getpid(), a);
  if (tail) fputs(tail, f);
  fputc('\n', f);
  fclose(f);
}

static void stats_text(char* buf, size_t n) {
  snprintf(buf, n,
           " evaluations=%lld engine_evaluations=%lld max_concurrent=%d engine_max_concurrent=%d threads=%d"
           " engine_threads=%d hslot_calls=%lld context_size_errors=%lld point_size_errors=%lld",
           (long long)atomic_load(&n_eval), (long long)atomic_load(&n_engine_eval), atomic_load(&max_conc),
           atomic_load(&max_conc_engine), atomic_load(&n_threads), atomic_load(&n_threads_engine),
           (long long)atomic_load(&n_hslot), (long long)atomic_load(&n_context_bad), (long long)atomic_load(&n_point_bad));
}

__attribute__((constructor)) static void on_load(void) { marker("load %lld", 0, NULL); }
__attribute__((destructor)) static void on_unload(void) { marker("unload %lld", 0, NULL); }

/* out[0..10]: evaluations, engine evaluations, max concurrent, engine max concurrent, threads, engine threads, H-driven
   entry calls, context size errors, point size errors, creates, destroys */
AXMP_PLUGIN_EXPORT void axmp_test_law_stats(long long out[11]) {
  out[0] = atomic_load(&n_eval);
  out[1] = atomic_load(&n_engine_eval);
  out[2] = atomic_load(&max_conc);
  out[3] = atomic_load(&max_conc_engine);
  out[4] = atomic_load(&n_threads);
  out[5] = atomic_load(&n_threads_engine);
  out[6] = atomic_load(&n_hslot);
  out[7] = atomic_load(&n_context_bad);
  out[8] = atomic_load(&n_point_bad);
  out[9] = atomic_load(&n_create);
  out[10] = atomic_load(&n_destroy);
}

static double now_s(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static void raise_max(atomic_int* m, int v) {
  int cur = atomic_load(m);
  while (v > cur && !atomic_compare_exchange_weak(m, &cur, v)) {
  }
}

/* waits up to 200 ms until at least two evaluations are in progress (this one included) */
static void wait_for_company(atomic_int* counter) {
  const double t0 = now_s();
  struct timespec pause = {0, 20000};
  while (atomic_load(counter) < 2 && now_s() - t0 < 0.2) nanosleep(&pause, NULL);
}

/* ----------------------------------------------------------------------------------------------------- the law */
typedef struct {
  long long id;
  double mu_r, B_sat, B_max, smooth_Js, sharpness;
  double jacobian_scale, energy_scale, vector_scale;
  double slope_above, slope_factor, H0, flat_above, energy_factor_above, energy_factor;
  double nan_from, nan_to, status_from, status_to, tangent_nan_from, energy_nan_from;
  int racy, rendezvous;
  double S[3][3], K[3][3]; /* tensor law, in units of 1/mu0 */
} law_t;

/* the built-in knee law, operation for operation */
static double knee_H(const law_t* L, double B) {
  if (B <= L->B_sat) return B / (mu0 * L->mu_r);
  return L->B_sat / (mu0 * L->mu_r) + (B - L->B_sat) / mu0;
}
static double knee_dHdB(const law_t* L, double B) { return B <= L->B_sat ? 1.0 / (mu0 * L->mu_r) : 1.0 / mu0; }
static double knee_energy(const law_t* L, double B) {
  if (B <= L->B_sat) return 0.5 * B * B / (mu0 * L->mu_r);
  double d = B - L->B_sat;
  return 0.5 * L->B_sat * L->B_sat / (mu0 * L->mu_r) + L->B_sat / (mu0 * L->mu_r) * d + 0.5 * d * d / mu0;
}

static int in_band(double B, double from, double to) { return !isnan(from) && B >= from && B <= to; }

/* the smooth law, written without cancellation: with a = 1 - Js k (= initial reluctivity times mu0),
   H = (a B + Js (x - tanh x)) / mu0, dH/dB = (a + Js k tanh^2 x) / mu0, w = (a B^2 / 2 + (Js / k)(x^2 / 2 - ln cosh x)) / mu0,
   x = k B, with the series of x - tanh x and x^2/2 - ln cosh x below |x| = 0.01 (four terms: below 1e-17 relative);
   valid for k B below about 700 (sinh overflows beyond) */
static void smooth_law(const law_t* L, double B, double* h, double* d, double* w) {
  const double Js = L->smooth_Js, k = L->sharpness * (L->mu_r - 1.0) / (L->mu_r * Js);
  const double a = (L->mu_r - L->sharpness * (L->mu_r - 1.0)) / L->mu_r;
  const double x = k * B, t = tanh(x);
  double xmt, x2mlc;
  if (fabs(x) < 0.01) {
    const double x2 = x * x;
    xmt = x * x2 * (1.0 / 3 - x2 * (2.0 / 15 - x2 * (17.0 / 315 - x2 * (62.0 / 2835))));
    x2mlc = x2 * x2 * (1.0 / 12 - x2 * (1.0 / 45 - x2 * (17.0 / 2520 - x2 * (31.0 / 14175))));
  } else {
    xmt = x - t;
    const double sh = sinh(0.5 * x);
    x2mlc = 0.5 * x * x - log1p(2.0 * sh * sh); /* ln cosh x = ln(1 + 2 sinh^2(x/2)), to a few eps relative */
  }
  *h = (a * B + Js * xmt) / mu0;
  *d = (a + Js * k * t * t) / mu0;
  *w = (0.5 * a * B * B + Js / k * x2mlc) / mu0;
}

/* the scalar law with its planted defects; each defect is skipped entirely when off, so the knee keeps its bits */
static void scalar_law(const law_t* L, double B, double* h, double* d, double* w) {
  double H, D, W;
  if (L->smooth_Js > 0.0) {
    smooth_law(L, B, &H, &D, &W);
  } else {
    H = knee_H(L, B);
    D = knee_dHdB(L, B);
    W = knee_energy(L, B);
  }
  if (!isnan(L->slope_above) && B > L->slope_above) {
    const double T = L->slope_above, e = B - T;
    H = knee_H(L, T) + L->slope_factor * e / mu0;
    D = L->slope_factor / mu0;
    W = knee_energy(L, T) + knee_H(L, T) * e + 0.5 * L->slope_factor * e * e / mu0;
  }
  if (L->H0 != 0.0) {
    W = W + L->H0 * B;
    H = H + L->H0;
  }
  if (!isnan(L->flat_above) && B > L->flat_above) {
    double hT, dT, wT;
    law_t M = *L;
    M.flat_above = NAN;
    M.energy_factor_above = NAN;
    scalar_law(&M, L->flat_above, &hT, &dT, &wT);
    H = hT;
    D = 0.0;
    W = wT + hT * (B - L->flat_above);
  }
  if (L->jacobian_scale != 1.0) D = D * L->jacobian_scale;
  if (L->energy_scale != 1.0) W = W * L->energy_scale;
  if (!isnan(L->energy_factor_above) && B > L->energy_factor_above) {
    double hT, dT, wT;
    law_t M = *L;
    M.energy_factor_above = NAN;
    scalar_law(&M, L->energy_factor_above, &hT, &dT, &wT);
    W = wT + L->energy_factor * (W - wT);
  }
  if (in_band(B, L->nan_from, L->nan_to)) H = D = W = NAN;
  if (!isnan(L->tangent_nan_from) && B >= L->tangent_nan_from) D = NAN;
  if (!isnan(L->energy_nan_from) && B >= L->energy_nan_from) W = NAN;
  *h = H;
  *d = D;
  *w = W;
}

/* BHLaw::nu and BHLaw::dnu_dB2 of the built-in laws */
static double nu_of(const law_t* L, double B) {
  double h, d, w;
  if (B < 1e-12) {
    scalar_law(L, 0.0, &h, &d, &w);
    return d;
  }
  scalar_law(L, B, &h, &d, &w);
  return h / B;
}
static double dnu_dB2_of(const law_t* L, double B) {
  double h, d, w;
  if (B < 1e-9) return 0.0;
  scalar_law(L, B, &h, &d, &w);
  return (d - h / B) / (2.0 * B * B);
}

/* ------------------------------------------------------------------------------------------- the boundary checks */
static int host_structs_ok(const axmp_law_context_v1* ctx, const axmp_magnetic_law_point_v1* out) {
  int ok = 1;
  if (!ctx || ctx->size != sizeof(axmp_law_context_v1)) {
    atomic_fetch_add(&n_context_bad, 1);
    ok = 0;
  }
  if (!out || out->size != sizeof(axmp_magnetic_law_point_v1)) {
    atomic_fetch_add(&n_point_bad, 1);
    ok = 0;
  }
  return ok;
}

/* entry bookkeeping of one evaluation; returns whether another evaluation was in progress during it */
static void enter(const law_t* L, unsigned want) {
  const int engine = want != AXMP_LAW_WANT_ALL;
  atomic_fetch_add(&n_eval, 1);
  const int k = atomic_fetch_add(&inside, 1) + 1;
  raise_max(&max_conc, k);
  if (!t_seen) {
    t_seen = 1;
    atomic_fetch_add(&n_threads, 1);
  }
  if (engine) {
    atomic_fetch_add(&n_engine_eval, 1);
    const int ke = atomic_fetch_add(&inside_engine, 1) + 1;
    raise_max(&max_conc_engine, ke);
    if (!t_seen_engine) {
      t_seen_engine = 1;
      atomic_fetch_add(&n_threads_engine, 1);
    }
    if (L->rendezvous && !t_waited_engine) {
      t_waited_engine = 1;
      wait_for_company(&inside_engine);
      raise_max(&max_conc_engine, atomic_load(&inside_engine));
    }
  }
  if (L->racy && !t_waited) {
    t_waited = 1;
    wait_for_company(&inside);
  }
  raise_max(&max_conc, atomic_load(&inside));
}
static void leave(unsigned want) {
  atomic_fetch_sub(&inside, 1);
  if (want != AXMP_LAW_WANT_ALL) atomic_fetch_sub(&inside_engine, 1);
}

/* ------------------------------------------------------------------------------------------------ the entries */
static int set_param(law_t* L, const char* name, double v) {
  struct {
    const char* n;
    double* p;
  } t[] = {{"mu_r", &L->mu_r},
           {"B_sat_T", &L->B_sat},
           {"B_max_T", &L->B_max},
           {"smooth_Js_T", &L->smooth_Js},
           {"sharpness", &L->sharpness},
           {"jacobian_scale", &L->jacobian_scale},
           {"energy_scale", &L->energy_scale},
           {"vector_scale", &L->vector_scale},
           {"slope_above_T", &L->slope_above},
           {"slope_factor", &L->slope_factor},
           {"H0_A_m", &L->H0},
           {"flat_above_T", &L->flat_above},
           {"energy_factor_above_T", &L->energy_factor_above},
           {"energy_factor", &L->energy_factor},
           {"nan_from_T", &L->nan_from},
           {"nan_to_T", &L->nan_to},
           {"status_from_T", &L->status_from},
           {"status_to_T", &L->status_to},
           {"tangent_nan_from_T", &L->tangent_nan_from},
           {"energy_nan_from_T", &L->energy_nan_from},
           {"s11", &L->S[0][0]},
           {"s22", &L->S[1][1]},
           {"s33", &L->S[2][2]},
           {"s12", &L->S[0][1]},
           {"s13", &L->S[0][2]},
           {"s23", &L->S[1][2]},
           {"k12", &L->K[0][1]},
           {"k13", &L->K[0][2]},
           {"k23", &L->K[1][2]}};
  for (size_t i = 0; i < sizeof t / sizeof t[0]; ++i)
    if (strcmp(name, t[i].n) == 0) {
      *t[i].p = v;
      return 1;
    }
  if (strcmp(name, "racy") == 0) return (L->racy = v != 0.0), 1;
  if (strcmp(name, "rendezvous") == 0) return (L->rendezvous = v != 0.0), 1;
  return 0;
}

static int my_rank(void) {
  const char* names[] = {"OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK", "SLURM_PROCID"};
  for (size_t i = 0; i < sizeof names / sizeof names[0]; ++i) {
    const char* v = getenv(names[i]);
    if (v && *v) return atoi(v);
  }
  return 0;
}

static int law_create(const axmp_law_parameters_v1* p, void** instance, double* B_max_T, char* message,
                      size_t message_size) {
  *instance = NULL;
  if (!p || p->size != sizeof(axmp_law_parameters_v1) || !p->json) {
    snprintf(message, message_size, "test plug-in: the parameters are not the version-1 struct");
    return 2;
  }
  law_t* L = (law_t*)calloc(1, sizeof(law_t));
  if (!L) return 3;
  L->mu_r = 1000.0;
  L->B_sat = 2.0;
  L->B_max = INFINITY;
  L->sharpness = 1.0;
  L->jacobian_scale = L->energy_scale = L->vector_scale = 1.0;
  L->slope_above = L->flat_above = L->energy_factor_above = NAN;
  L->slope_factor = 1.0;
  L->energy_factor = 1.0;
  L->nan_from = L->status_from = L->tangent_nan_from = L->energy_nan_from = NAN;
  L->nan_to = L->status_to = INFINITY;
  const double S0[3][3] = {{1e-3, 2e-4, 0.0}, {2e-4, 2e-3, 1e-4}, {0.0, 1e-4, 5e-3}};
  memcpy(L->S, S0, sizeof S0);
  if (LAW_ANISO == 1) L->K[0][1] = 1e-3;
  double fail = 0.0, fail_rank = -1.0;
  for (size_t i = 0; i < p->count; ++i) {
    if (strcmp(p->names[i], "fail_create") == 0) fail = p->values[i];
    else if (strcmp(p->names[i], "fail_create_on_rank") == 0) fail_rank = p->values[i];
    else if (!set_param(L, p->names[i], p->values[i])) {
      snprintf(message, message_size, "test plug-in: unknown parameter '%s'", p->names[i]);
      free(L);
      return 4;
    }
  }
  if (fail != 0.0 || (fail_rank >= 0.0 && (int)fail_rank == my_rank())) {
    snprintf(message, message_size, "test plug-in: create failed as asked (rank %d)", my_rank());
    free(L);
    return 5;
  }
  /* the tensor law: S symmetric from its upper triangle, K antisymmetric */
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < i; ++j) {
      L->S[i][j] = L->S[j][i];
      L->K[i][j] = -L->K[j][i];
    }
  L->id = atomic_fetch_add(&n_create, 1) + 1;
  *B_max_T = L->B_max;
  *instance = L;
  marker("create %lld %lld", L->id, NULL);
  return 0;
}

static void law_destroy(void* instance) {
  law_t* L = (law_t*)instance;
  if (!L) return;
  atomic_fetch_add(&n_destroy, 1);
  char tail[512], head[64];
  stats_text(tail, sizeof tail);
  snprintf(head, sizeof head, " %lld", L->id);
  char line[600];
  snprintf(line, sizeof line, "%s%s", head, tail);
  marker("destroy %lld", 0, line);
  free(L);
}

static int law_evaluate(const void* instance, const double B[3], double Bnorm, const axmp_law_context_v1* ctx,
                        unsigned want, axmp_magnetic_law_point_v1* out) {
  const law_t* L = (const law_t*)instance;
  if (!host_structs_ok(ctx, out)) return 6;
  enter(L, want);
  int status = 0;
  if (in_band(Bnorm, L->status_from, L->status_to)) status = 1;
  if (LAW_ANISO) {
    double A[3][3];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) A[i][j] = (L->S[i][j] + L->K[i][j]) / mu0;
    if (want & AXMP_LAW_WANT_H)
      for (int i = 0; i < 3; ++i) out->H[i] = A[i][0] * B[0] + A[i][1] * B[1] + A[i][2] * B[2];
    if (want & AXMP_LAW_WANT_TANGENT)
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) out->dHdB[3 * i + j] = A[i][j] * (j == i ? L->jacobian_scale : 1.0);
    if (want & AXMP_LAW_WANT_ENERGY) {
      double q = 0.0;
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) q += B[i] * L->S[i][j] * B[j];
      out->w = 0.5 * q / mu0 * L->energy_scale;
    }
    out->extrapolated = Bnorm > L->B_max;
  } else {
    /* BHLaw::evaluate of the built-in isotropic laws, operation for operation */
    out->extrapolated = Bnorm > L->B_max;
    if (want & (AXMP_LAW_WANT_H | AXMP_LAW_WANT_TANGENT)) {
      const double nu = nu_of(L, Bnorm);
      if (want & AXMP_LAW_WANT_H)
        for (int i = 0; i < 3; ++i) out->H[i] = B[i] * nu;
      if ((want & AXMP_LAW_WANT_H) && L->vector_scale != 1.0)
        for (int i = 0; i < 3; ++i) out->H[i] *= L->vector_scale;
      if (want & AXMP_LAW_WANT_TANGENT) {
        double K[3][3];
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j) K[i][j] = 0.0;
        for (int i = 0; i < 3; ++i) K[i][i] = nu;
        const double d2 = 2.0 * dnu_dB2_of(L, Bnorm);
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j) K[i][j] += d2 * B[i] * B[j];
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j) out->dHdB[3 * i + j] = K[i][j];
      }
    }
    if (want & AXMP_LAW_WANT_ENERGY) {
      double h, d, w;
      scalar_law(L, Bnorm, &h, &d, &w);
      out->w = w;
    }
  }
  if (L->racy && atomic_load(&inside) >= 2 && (want & AXMP_LAW_WANT_H))
    for (int i = 0; i < 3; ++i) out->H[i] *= 1.0 + 1e-6;
  leave(want);
  return status;
}

static int law_evaluate_isotropic(const void* instance, double B, unsigned want, double out[3]) {
  const law_t* L = (const law_t*)instance;
  enter(L, want);
  int status = in_band(B, L->status_from, L->status_to) ? 1 : 0;
  double h, d, w;
  scalar_law(L, B, &h, &d, &w);
  if (want & AXMP_LAW_WANT_H) out[0] = h;
  if (want & AXMP_LAW_WANT_TANGENT) out[1] = d;
  if (want & AXMP_LAW_WANT_ENERGY) out[2] = w;
  if (L->racy && atomic_load(&inside) >= 2 && (want & AXMP_LAW_WANT_H)) out[0] *= 1.0 + 1e-6;
  leave(want);
  return status;
}

/* the knee in the H-driven direction (closed form); counted, never needed by a version-1 host */
static int law_evaluate_H(const void* instance, const double H[3], double Hnorm, const axmp_law_context_v1* ctx,
                          unsigned want, double rtol, int max_steps, const double* B_guess,
                          axmp_magnetic_colaw_point_v1* out) {
  (void)ctx;
  (void)want;
  (void)rtol;
  (void)max_steps;
  (void)B_guess;
  const law_t* L = (const law_t*)instance;
  atomic_fetch_add(&n_hslot, 1);
  const double Hs = L->B_sat / (mu0 * L->mu_r);
  const double b = Hnorm <= Hs ? mu0 * L->mu_r * Hnorm : L->B_sat + mu0 * (Hnorm - Hs);
  const double ms = Hnorm > 0.0 ? b / Hnorm : mu0 * L->mu_r, md = Hnorm <= Hs ? mu0 * L->mu_r : mu0;
  for (int i = 0; i < 3; ++i) out->B[i] = ms * H[i];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      const double hh = Hnorm > 0.0 ? H[i] * H[j] / (Hnorm * Hnorm) : 0.0;
      out->dBdH[3 * i + j] = (i == j ? ms : 0.0) + (md - ms) * hh;
    }
  out->wco = Hnorm * b - knee_energy(L, b);
  out->extrapolated = 0;
  out->converged = 1;
  out->evaluations = 0;
  return 0;
}

/* -------------------------------------------------------------------------------------------- the descriptor */
#if DESC_SIZE_MODE == 2
static struct {
  axmp_magnetic_law_v1 d;
  char later_members[64];
} big;
#define DESCRIPTOR big.d
#else
static axmp_magnetic_law_v1 descriptor_storage;
#define DESCRIPTOR descriptor_storage
#endif

static const axmp_magnetic_law_v1* describe(void) {
  axmp_magnetic_law_v1* d = &DESCRIPTOR;
  memset(d, 0, sizeof *d);
  d->size = sizeof(axmp_magnetic_law_v1);
#if DESC_SIZE_MODE == 1
  d->size = AXMP_MAGNETIC_LAW_V1_CORE_SIZE;
#elif DESC_SIZE_MODE == 2
  d->size = sizeof big;
  memset(big.later_members, 0x5a, sizeof big.later_members);
#elif DESC_SIZE_MODE == 3
  d->size = AXMP_MAGNETIC_LAW_V1_CORE_SIZE - sizeof(void*);
#endif
  d->abi_version = DESC_VERSION;
  d->flags = LAW_FLAGS;
  d->name = LAW_ANISO ? "test tensor law" : "test knee law";
  d->version = "test 1";
  d->create = law_create;
  d->destroy = law_destroy;
  d->evaluate = LAW_VECTOR ? law_evaluate : NULL;
  d->evaluate_isotropic = LAW_SCALAR ? law_evaluate_isotropic : NULL;
  d->coenergy = DESC_COENERGY;
  d->state_size = DESC_STATE;
  d->evaluate_H = DESC_HSLOT ? law_evaluate_H : NULL;
  d->reserved[0] = DESC_RESERVED ? (void*)d : NULL;
#if DESC_SIZE_MODE == 1
  /* beyond the declared size: values a host must not read */
  d->coenergy = 1;
  d->state_size = 99;
  d->evaluate_H = law_evaluate_H;
  d->reserved[0] = (void*)d;
#endif
  return d;
}

#ifndef DESC_NO_ENTRY
AXMP_PLUGIN_EXPORT const axmp_magnetic_law_v1* axmp_magnetic_law_v1_entry(void) { return describe(); }
#else
/* a near miss of the entry's name: the library loads, the entry is missing */
AXMP_PLUGIN_EXPORT const axmp_magnetic_law_v1* axmp_magnetic_law_entry(void) { return describe(); }
#endif
