// Thin surfaces in the 3D static engine: the crack of the serial mesh along tagged interior faces, the partition that
// keeps the two faces of every pair on one rank, the traces and the linear form over pairs of boundary faces, the
// gradient of potentials single-valued across the surfaces, the cleaning groups, the two-stage definiteness guard, the
// gauge factor and the jump correction of the preconditioner. Internal (MPI builds only).
//
// The C++ tests cpp/tests/test_thin_surface3d_*.cpp call this interface; what is declared here is their contract.
#pragma once

#include <array>
#include <functional>
#include <limits>
#include <memory>
#include <vector>

#include <mfem.hpp>

#include "model_errors.hpp"

namespace axmp {
namespace surface3d {

// Error codes thrown (axmp::Error::code()) by the functions below: rows of the code table.
inline constexpr const char* kUnderresolved = model::codes::surface_underresolved;
inline constexpr const char* kPartitionFailed = model::codes::surface_partition_failed;

// ------------------------------------------------------------------ the crack (serial; identical on every rank)

struct CrackOptions {
  // Boundary attribute of each surface's faces, one per surface (surface k = index k). The faces are interior boundary
  // elements of the input mesh; the side their normal (x1 - x0) x (x2 - x0) points to is the surface's "+" side.
  std::vector<int> surface_attrs;
  // Element attributes of superconducting regions: a tagged face whose two elements both carry one of these attributes,
  // the same one, is not cracked (the body stays one body).
  std::vector<int> uncut_element_attrs;
};

struct Pair {
  int bdr_plus = -1, bdr_minus = -1;    // the two boundary elements of the cracked mesh
  int elem_plus = -1, elem_minus = -1;  // their elements
  int surface = -1;                     // index into CrackOptions::surface_attrs
  std::array<int, 3> perm{{-1, -1, -1}};  // vertex i of bdr_plus and vertex perm[i] of bdr_minus copy one input vertex
};

struct Crack {
  std::unique_ptr<mfem::Mesh> mesh;  // the cracked mesh: the input elements in their order, attributes and vertex order
  std::vector<int> vertex_origin;    // vertex of `mesh` -> vertex of the input mesh; non-decreasing (copies follow it)
  std::vector<int> minus_attrs;      // boundary attribute of the "-" copies of surface k (the "+" copies keep
                                     // surface_attrs[k])
  std::vector<Pair> pairs;           // one per cracked face, in the order of the input boundary elements
  long uncracked_faces = 0;          // tagged faces left whole by the superconductor rule
};

// Cracks `m` (not modified). Every vertex of a cracked face gets one copy per class of the elements around it that are
// connected through faces that are not cracked (one class: a rim vertex, single); the copies of input vertex i are
// numbered directly after it, so every element keeps the relative order of its vertices. Curved meshes get their nodes
// copied element by element. Throws axmp::Error with code kUnderresolved when the copies cannot separate the two sides
// of an interior edge of the cracked faces (both of its vertices single, or, at a vertex where surfaces touch, the
// same copies on both sides), or of a face whose three vertices are single; details: JSON with "edges", the number of
// such edges, and "location", [x, y, z] of the midpoint of one of them. Throws an axmp::Error for a tagged face with
// fewer than two elements (on the outer boundary).
Crack crack_mesh(mfem::Mesh& m, const CrackOptions& opt);

// ------------------------------------------------------------------ the partition

struct PartitionReport {
  long pairs_split = 0;     // pairs whose two elements were on different ranks before the fix
  long elements_moved = 0;  // elements whose rank the fix changed (the repair included)
  int largest_group = 1;    // the largest number of elements linked by pairs
  int ranks_repaired = 0;   // ranks that the fix left empty and the repair filled
};

// Groups the elements linked by pairs (union-find; every element not in a pair is a group of one) and moves each group
// to the rank of its lowest element. A rank left without elements receives the lowest-numbered group (the group of the
// lowest element) of the rank with most elements (the lowest such rank), repeated until no rank is empty; when that
// would empty the giving rank, throws axmp::Error with code kPartitionFailed (details: {"ranks": nranks}). Deterministic.
// `part` may be any array (a test passes one that splits every pair).
void fix_partition(std::vector<int>& part, int nranks, const std::vector<Pair>& pairs, PartitionReport& rep);

// The engine's partition: mfem::Mesh::GeneratePartitioning(nranks, 1) of the UNCRACKED mesh under the METIS lock,
// then fix_partition. With nranks == 1, all zeros and METIS is not called. Without pairs, exactly METIS's array.
std::vector<int> partition(mfem::Mesh& uncracked, const std::vector<Pair>& pairs, int nranks, PartitionReport& rep);

// ------------------------------------------------------------------ pairs on a ParMesh

struct LocalPair {
  int bdr_plus = -1, bdr_minus = -1, elem_plus = -1, elem_minus = -1, surface = -1;  // local numbers
  std::array<int, 3> perm{{-1, -1, -1}};
};

// The pairs of `c` whose elements are on this rank, in local numbers, for the ParMesh built from c.mesh with `part`
// (empty `part`: one rank). Collective: throws axmp::Error on every rank when any pair is split across ranks.
std::vector<LocalPair> local_pairs(const Crack& c, const std::vector<int>& part, mfem::ParMesh& pm);

// The traces of one pair at the points of a triangle rule of degree quad_order.
struct PairTrace {
  int pair = -1;             // index into the local pair list
  mfem::Array<int> vdofs[2];  // signed vdofs of the "+" (0) and "-" (1) boundary elements (GetBdrElementVDofs)
  struct Point {
    double weight = 0;              // quadrature weight times the area element of the "+" face
    double x[3] = {0, 0, 0};        // the physical point (the same on both faces)
    double n[3] = {0, 0, 0};        // unit normal from "-" into "+"
    mfem::IntegrationPoint ip[2];   // the point on each boundary element's reference triangle
    // In the basis of the coefficients u.GetSubVector(vdofs[s]) (DOF transformations applied): trace[s] (dofs x 3)
    // holds the tangential trace of each basis function of side s, bn[s] its n . curl with the common n above.
    mfem::DenseMatrix trace[2];
    mfem::Vector bn[2];
  };
  std::vector<Point> points;
};
void for_each_pair_trace(mfem::ParFiniteElementSpace& fes, const std::vector<LocalPair>& pairs, int quad_order,
                         const std::function<void(const PairTrace&)>& f);

// Coefficients per surface of the linear pair form
//   a(u, v) = sum_k int_Gamma_k  jump[k] [u]_t . [v]_t + normal_plus[k] Bn+(u) Bn+(v) + normal_minus[k] Bn-(u) Bn-(v)
// with [u]_t = u_t,+ - u_t,- and Bn+- = n . curl u on each side (n from "-" to "+"); triangle rule of degree 2p + 1.
struct PairCoefficients {
  std::vector<double> jump, normal_plus, normal_minus;
};
// Adds the pair matrices to `local`, the local matrix of a ParBilinearForm on `fes` after Assemble() and before
// Finalize() (rank-local pairs; ParallelAssemble then sums over ranks).
void add_pair_form(mfem::ParFiniteElementSpace& fes, const std::vector<LocalPair>& pairs, const PairCoefficients& c,
                   mfem::SparseMatrix& local);

// ------------------------------------------------------------------ potentials single-valued across the surfaces

// E: the H1 space of the uncracked ParMesh into the H1 space (same order) of the cracked one, built from the same
// partition; element by element with "set" semantics, restricted on the range side. True DOFs to true DOFs.
std::unique_ptr<mfem::HypreParMatrix> h1_injection(mfem::ParFiniteElementSpace& h1_uncracked,
                                                   mfem::ParFiniteElementSpace& h1_cracked);
// G_tied = G_cracked E: true H1 DOFs of the uncracked space to true ND DOFs of the cracked space.
std::unique_ptr<mfem::HypreParMatrix> tied_gradient(mfem::ParFiniteElementSpace& h1_uncracked,
                                                    mfem::ParFiniteElementSpace& h1_cracked,
                                                    mfem::ParFiniteElementSpace& nd_cracked);
// Superconducting bodies that touch across a surface (a pair with its two elements in two different bodies) form one
// cleaning group. body_of_element: body index of each serial element, -1 for none. Returns the group of each body
// (size: the largest body index + 1); groups are numbered in the order of their smallest body index.
std::vector<int> cleaning_groups(const std::vector<int>& body_of_element, const std::vector<Pair>& pairs, int& ngroups);

// ------------------------------------------------------------------ the definiteness guard

struct GuardStage1 {
  double rho_max = 0;  // max over elements with faces on surfaces of lambda_max(K_K^+ N_K)
  double min_h_perp_over_d = std::numeric_limits<double>::infinity();  // h_perp = 3 |K| / |F|
  long elements = 0;   // elements with a face on a surface
};
// K_K = int_K curl.curl, N_K = sum over the faces F of K on surface k of (thickness[k] / 2) int_F (n.curl)(n.curl).
// Collective; reduced over the ranks.
GuardStage1 guard_stage1(mfem::ParFiniteElementSpace& fes, const std::vector<LocalPair>& pairs,
                         const std::vector<double>& thickness);

struct GuardStage2 {
  double lambda_max = 0;       // the largest Ritz value (a lower bound of lambda_max); NaN when a value was not finite
  int steps = 0;               // Lanczos steps
  double residual = 0;         // the last Ritz residual
  bool converged = false;      // the stopping test was met with finite values; otherwise the rule refuses
};
// lambda_max of A_plus^-1 N by Lanczos in the A_plus inner product, on the true DOFs not in ess_tdofs (A_plus: SPD on
// them; its ess rows and columns are ignored). solve(b, x) applies A_plus^-1 to the caller's tolerance (b and x
// vanish on ess_tdofs; entries of N in ess rows or columns are ignored too). Converged when residual < rtol * lambda or
// when the Krylov space is exhausted; not converged after max_steps (lambda_max is then a lower bound) or when a value
// is not finite (a failed solve: lambda_max is NaN, and the iteration stops before LAPACK sees it). Collective: every
// rank returns rank 0's values.
GuardStage2 guard_stage2(mfem::HypreParMatrix& A_plus, mfem::HypreParMatrix& N, const mfem::Array<int>& ess_tdofs,
                         const std::function<void(const mfem::Vector&, mfem::Vector&)>& solve, double rtol = 1e-4,
                         int max_steps = 100);

enum class GuardVerdict { pass, warn, refuse };
struct GuardDecision {
  GuardVerdict verdict = GuardVerdict::pass;
  bool stage2_ran = false;
  bool stage2_failed = false;  // stage 2 gave no usable value (not finite, or not converged): refused
  double rho_max = 0;
  double lambda = -1;  // stage 2's lambda_max; -1 when it did not run
};
// The rule, failing closed. Pass when rho_max < 1 (stage2 is not called). Otherwise stage2() runs: refuse when its value
// is not finite or it did not converge (its value is then only a lower bound, so lambda_max may lie above 0.95 whatever
// the bound), or at lambda >= 0.95; warn above 0.5; pass otherwise.
GuardDecision guard_decide(double rho_max, const std::function<GuardStage2()>& stage2);
// The same with a stage 2 that returns lambda alone, taken as converged (a value that is not finite is refused).
GuardDecision guard_decide(double rho_max, const std::function<double()>& stage2);

// ------------------------------------------------------------------ the solver

// Factor of the gauge mass kappa nu_e / h_e^2 of each local element: 1 + h_e / (nu_e P_min,e) on an element with a face
// on a surface (P_min,e: the smallest permeance[k] of its faces' surfaces), exactly 1 elsewhere. h_e and nu_e: per
// local element, as the engine's gauge uses them.
std::vector<double> sheet_gauge_factors(mfem::ParMesh& pm, const std::vector<LocalPair>& pairs,
                                        const std::vector<double>& permeance, const std::vector<double>& h_e,
                                        const std::vector<double>& nu_e);

// The unknowns of the jump space below: the true DOFs of h1_cracked that this rank owns (local true-DOF numbers,
// sorted) and that lie on a "+" boundary element of the pairs and on no "-" one, the "+" copies of the split vertices,
// edges and faces. The markers are combined over the ranks that share a DOF (pairs are rank-local, but a DOF of a pair's
// face can be owned by another rank). Collective.
std::vector<int> jump_space_dofs(mfem::ParFiniteElementSpace& h1_cracked, const std::vector<LocalPair>& pairs);

// The symmetric multiplicative jump correction around `base` (jump, base, jump): the jump space is the cracked
// gradients of the H1 functions on the "+" copies of the split vertices, edges and faces of the surfaces (H1 DOFs on
// "+" boundary elements and not on "-" ones), G_j = G_cracked S, with one BoomerAMG V-cycle on G_j^T A G_j. A has its
// ess rows and columns eliminated; the result zeroes ess_tdofs of its output. `base` (for example hypre's AMS with the
// engine's options) zeroes them too. Kept alive by the caller: A, base, G_cracked, h1_cracked.
std::unique_ptr<mfem::Solver> jump_preconditioner(mfem::HypreParMatrix& A, mfem::Solver& base,
                                                  mfem::ParFiniteElementSpace& h1_cracked,
                                                  mfem::HypreParMatrix& G_cracked, const std::vector<LocalPair>& pairs,
                                                  const mfem::Array<int>& ess_tdofs);

}  // namespace surface3d
}  // namespace axmp
