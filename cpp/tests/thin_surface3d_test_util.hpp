// Shared helpers of the C++ tests of thin surfaces in the 3D static engine (cpp/tests/test_thin_surface3d_*.cpp): check
// macros reduced over the MPI ranks, and structured tetrahedral meshes of a unit cube with lattice-aligned interior
// surfaces tagged as interior boundary elements. The tests are built in MPI builds only (CMakeLists.txt).
//
// The meshes: n^3 cubes, each split into the six Kuhn tetrahedra (vertices v0, v0 + e_a, v0 + e_a + e_b, v0 + 1 for each
// permutation (a, b, c)), which is conforming. The vertex numbering is a seeded random permutation of the lattice, so
// that faces and edges get every orientation; interior vertices may be moved by a seeded jitter (a fraction of h in
// each coordinate), so that the elements are general tetrahedra. A surface is a union of lattice rectangles (axis, the
// plane's lattice coordinate, a range in each of the two other axes, an optional rectangular hole); its faces become
// boundary elements of the surface's attribute, ordered so that (x1 - x0) x (x2 - x0) points along `sign` times the
// rectangle's axis: the "+" side is the side of increasing coordinate for sign = +1. The mesh is written in MFEM's
// format and read back with mfem::Mesh(stream, 1, 1, true), the 3D engine's load (edges, refinement marking, orientation
// fix).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <mfem.hpp>

#if defined(MFEM_USE_MPI)
#include <mpi.h>
#endif

#include "../src/thin_surface3d.hpp"

namespace ts3t {

// ------------------------------------------------------------------ checks (collective at the end)

inline int& failures() {
  static int f = 0;
  return f;
}
inline int rank() {
  int r = 0;
#if defined(MFEM_USE_MPI)
  MPI_Comm_rank(MPI_COMM_WORLD, &r);
#endif
  return r;
}
inline int nranks() {
  int n = 1;
#if defined(MFEM_USE_MPI)
  MPI_Comm_size(MPI_COMM_WORLD, &n);
#endif
  return n;
}
inline double gmax(double v) {
#if defined(MFEM_USE_MPI)
  MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
  return v;
}
inline double gmin(double v) {
#if defined(MFEM_USE_MPI)
  MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
#endif
  return v;
}
inline double gsum(double v) {
#if defined(MFEM_USE_MPI)
  MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
  return v;
}
inline long gsuml(long v) {
#if defined(MFEM_USE_MPI)
  MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
  return v;
}

// A check made on this rank: a failure is printed with the rank and counted. `ok` may differ between ranks; the
// verdict of the program is reduced at the end (finish()).
inline void check(bool ok, const char* fmt, ...) {
  if (ok) return;
  ++failures();
  char buf[2048];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  std::printf("FAIL [rank %d]: %s\n", rank(), buf);
  std::fflush(stdout);
}
// A check of a value that is the same on every rank (reduced already): printed once.
inline void check_all(bool ok, const char* fmt, ...) {
  if (ok) return;
  ++failures();
  if (rank() != 0) return;
  char buf[2048];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  std::printf("FAIL: %s\n", buf);
  std::fflush(stdout);
}
inline void note(const char* fmt, ...) {
  if (rank() != 0) return;
  va_list ap;
  va_start(ap, fmt);
  std::vprintf(fmt, ap);
  va_end(ap);
  std::printf("\n");
  std::fflush(stdout);
}
inline int finish(const char* name) {
  const long f = gsuml(failures());
  if (rank() == 0) std::printf(f ? "%s: %ld FAILURES\n" : "%s: OK\n", name, f);
  return f ? 1 : 0;
}
// A launcher that starts N one-rank jobs instead of one N-rank job must not pass for a multi-rank run
// (cmake/run_mpi_ctest.sh exports the rank count it asked for).
inline void check_expected_ranks() {
  if (const char* e = std::getenv("AXMP_EXPECT_RANKS"))
    check_all(nranks() == std::atoi(e), "started on %d rank(s), expected %s", nranks(), e);
}

// ------------------------------------------------------------------ structured meshes

struct Rect {
  int axis = 0;                 // the rectangle lies in the plane x_axis = c (lattice units)
  int c = 0;
  int lo[2] = {0, 0}, hi[2] = {0, 0};          // range along the axes (axis + 1) % 3 and (axis + 2) % 3
  int hole_lo[2] = {0, 0}, hole_hi[2] = {0, 0};  // an open rectangular hole (none when hole_lo == hole_hi)
  int sign = +1;                // the "+" side: increasing x_axis for +1
  // Drop the corner triangle at (hi[0], lo[1]) (drop_corner[0]) or at (lo[0], hi[1]) (drop_corner[1]). Every in-plane
  // diagonal of the Kuhn split runs from (a, b) to (a + 1, b + 1), so at those two corners of an open rectangle one
  // triangle has its three vertices on the rim, and its interior edge joins two rim vertices: the crack refuses that
  // (under-resolved). Open plates drop both; a corner on a junction line keeps its triangle.
  bool drop_corner[2] = {false, false};
};
struct Group {
  int attr = 0;
  std::vector<Rect> rects;
};
struct BoxSpec {
  int n = 4;                    // cells per side of the unit cube
  unsigned seed = 1;            // vertex permutation and jitter
  double jitter = 0.0;          // interior vertices move by up to +-jitter h / 2 in each coordinate
  std::vector<Group> groups;    // interior boundary groups: the surfaces and any other interior group
  std::function<int(const double c[3])> elem_attr;  // by the element's centroid in lattice units (default 1)
  int outer_attr = 901;         // the outer boundary
  int curved_order = 0;         // > 0: curved nodes of that order, then the smooth map `curve`
};

// The smooth map applied to a curved mesh's nodes (it fixes the cube's faces as sets and is close to the identity).
inline void curve(const mfem::Vector& x, mfem::Vector& y) {
  y = x;
  const double a = 0.02;
  y(0) += a * std::sin(M_PI * x(0)) * std::sin(2 * M_PI * x(1));
  y(1) += a * std::sin(M_PI * x(1)) * std::sin(2 * M_PI * x(2));
  y(2) += a * std::sin(M_PI * x(2)) * std::sin(2 * M_PI * x(0));
}

inline bool in_rect(const Rect& r, const int* p) {
  const int t1 = (r.axis + 1) % 3, t2 = (r.axis + 2) % 3;
  return p[r.axis] == r.c && p[t1] >= r.lo[0] && p[t1] <= r.hi[0] && p[t2] >= r.lo[1] && p[t2] <= r.hi[1];
}
inline bool is_dropped(const Rect& r, const int* a, const int* b, const int* c) {
  const int t1 = (r.axis + 1) % 3, t2 = (r.axis + 2) % 3;
  std::set<std::pair<int, int>> f = {{a[t1], a[t2]}, {b[t1], b[t2]}, {c[t1], c[t2]}};
  if (r.drop_corner[0] &&
      f == std::set<std::pair<int, int>>{{r.hi[0] - 1, r.lo[1]}, {r.hi[0], r.lo[1]}, {r.hi[0], r.lo[1] + 1}})
    return true;
  if (r.drop_corner[1] &&
      f == std::set<std::pair<int, int>>{{r.lo[0], r.hi[1] - 1}, {r.lo[0], r.hi[1]}, {r.lo[0] + 1, r.hi[1]}})
    return true;
  return false;
}
inline bool in_hole(const Rect& r, const double* cen) {
  if (r.hole_lo[0] == r.hole_hi[0]) return false;
  const int t1 = (r.axis + 1) % 3, t2 = (r.axis + 2) % 3;
  return cen[t1] > r.hole_lo[0] && cen[t1] < r.hole_hi[0] && cen[t2] > r.hole_lo[1] && cen[t2] < r.hole_hi[1];
}

struct Box {
  std::unique_ptr<mfem::Mesh> mesh;            // as the engine loads it
  std::vector<std::array<int, 3>> lattice;     // lattice point of each vertex
  int n = 0;
  long tagged[64] = {0};                       // faces written per group
};

inline Box make_box(const BoxSpec& s) {
  const int n = s.n, np = n + 1;
  auto lid = [&](int i, int j, int k) { return (i * np + j) * np + k; };
  const int nv = np * np * np;
  std::mt19937 rng(s.seed);
  std::vector<int> perm(nv);
  std::iota(perm.begin(), perm.end(), 0);
  std::shuffle(perm.begin(), perm.end(), rng);  // lattice id -> vertex number
  std::vector<std::array<int, 3>> lat(nv);
  std::vector<std::array<double, 3>> X(nv);
  std::uniform_real_distribution<double> U(-0.5, 0.5);
  const double h = 1.0 / n;
  for (int i = 0; i < np; ++i)
    for (int j = 0; j < np; ++j)
      for (int k = 0; k < np; ++k) {
        const int v = perm[lid(i, j, k)];
        lat[v] = {i, j, k};
        const bool interior = i > 0 && i < n && j > 0 && j < n && k > 0 && k < n;
        const double d0 = U(rng), d1 = U(rng), d2 = U(rng);
        const double f = interior ? s.jitter * h : 0.0;
        X[v] = {i * h + f * d0, j * h + f * d1, k * h + f * d2};
      }
  struct Tet { std::array<int, 4> v; int attr; };
  std::vector<Tet> tets;
  const int perms[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      for (int k = 0; k < n; ++k)
        for (auto& pa : perms) {
          int p[3] = {i, j, k};
          std::array<int, 4> v;
          v[0] = perm[lid(p[0], p[1], p[2])];
          for (int m = 0; m < 3; ++m) {
            ++p[pa[m]];
            v[m + 1] = perm[lid(p[0], p[1], p[2])];
          }
          double cen[3] = {0, 0, 0};
          for (int a = 0; a < 4; ++a)
            for (int c = 0; c < 3; ++c) cen[c] += lat[v[a]][c] / 4.0;
          // positive orientation on the lattice
          double e[3][3];
          for (int a = 0; a < 3; ++a)
            for (int c = 0; c < 3; ++c) e[a][c] = lat[v[a + 1]][c] - lat[v[0]][c];
          const double det = e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) -
                             e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) +
                             e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
          if (det < 0) std::swap(v[2], v[3]);
          tets.push_back({v, s.elem_attr ? s.elem_attr(cen) : 1});
        }
  // faces: tagged interior faces and the outer boundary
  std::set<std::array<int, 3>> seen;
  struct BF { std::array<int, 3> v; int attr; };
  std::vector<BF> bfs;
  Box out;
  out.n = n;
  auto lat3 = [&](int v) { return lat[v].data(); };
  for (const Tet& t : tets)
    for (int f = 0; f < 4; ++f) {
      std::array<int, 3> fv;
      for (int a = 0, m = 0; a < 4; ++a)
        if (a != f) fv[m++] = t.v[a];
      std::array<int, 3> key = fv;
      std::sort(key.begin(), key.end());
      if (!seen.insert(key).second) continue;
      double cen[3] = {0, 0, 0};
      for (int a = 0; a < 3; ++a)
        for (int c = 0; c < 3; ++c) cen[c] += lat[fv[a]][c] / 3.0;
      // outer boundary
      for (int ax = 0; ax < 3; ++ax) {
        for (int side = 0; side < 2; ++side) {
          const int cval = side ? n : 0;
          if (lat3(fv[0])[ax] == cval && lat3(fv[1])[ax] == cval && lat3(fv[2])[ax] == cval)
            bfs.push_back({fv, s.outer_attr});
        }
      }
      for (size_t g = 0; g < s.groups.size(); ++g) {
        bool in = false;
        int sign = 1, axis = 0;
        for (const Rect& r : s.groups[g].rects)
          if (in_rect(r, lat3(fv[0])) && in_rect(r, lat3(fv[1])) && in_rect(r, lat3(fv[2])) && !in_hole(r, cen) &&
              !is_dropped(r, lat3(fv[0]), lat3(fv[1]), lat3(fv[2]))) {
            in = true;
            sign = r.sign;
            axis = r.axis;
            break;
          }
        if (!in) continue;
        double a[3], b[3];
        for (int c = 0; c < 3; ++c) {
          a[c] = lat3(fv[1])[c] - lat3(fv[0])[c];
          b[c] = lat3(fv[2])[c] - lat3(fv[0])[c];
        }
        const double nrm[3] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
        std::array<int, 3> w = fv;
        if (nrm[axis] * sign < 0) std::swap(w[1], w[2]);
        bfs.push_back({w, s.groups[g].attr});
        if (g < 64) ++out.tagged[g];
      }
    }
  mfem::Mesh m(3, nv, static_cast<int>(tets.size()), static_cast<int>(bfs.size()), 3);
  for (int v = 0; v < nv; ++v) m.AddVertex(X[v].data());
  for (const Tet& t : tets) m.AddTet(t.v.data(), t.attr);
  for (const BF& b : bfs) m.AddBdrTriangle(b.v.data(), b.attr);
  m.FinalizeTopology(false);
  m.Finalize(false, true);
  std::stringstream ss;
  m.Print(ss);
  out.mesh = std::make_unique<mfem::Mesh>(ss, 1, 1, true);
  if (s.curved_order > 0) {
    out.mesh->SetCurvature(s.curved_order, false, 3, mfem::Ordering::byVDIM);
    out.mesh->Transform(curve);
  }
  out.lattice = lat;
  return out;
}

// The lattice point of each vertex of a mesh that make_box returned (the loader keeps the vertex numbering).
inline const int* lat_of(const Box& b, int v) { return b.lattice[v].data(); }

// Common surfaces of the tests (n divisible by 8).
// An open plate x = c, y and z in [lo, hi], without its two rim-only corner triangles.
inline Rect plate_x(int n, int c, int lo, int hi, int sign = +1) {
  Rect r;
  r.drop_corner[0] = r.drop_corner[1] = true;
  r.axis = 0;
  r.c = c;
  r.lo[0] = r.lo[1] = lo;
  r.hi[0] = r.hi[1] = hi;
  r.sign = sign;
  (void)n;
  return r;
}
// The six faces of the cube [lo, hi]^3, "+" outside.
inline std::vector<Rect> box_shell(int lo, int hi) {
  std::vector<Rect> out;
  for (int ax = 0; ax < 3; ++ax)
    for (int side = 0; side < 2; ++side) {
      Rect r;
      r.axis = ax;
      r.c = side ? hi : lo;
      r.lo[0] = r.lo[1] = lo;
      r.hi[0] = r.hi[1] = hi;
      r.sign = side ? +1 : -1;
      out.push_back(r);
    }
  return out;
}
// The four sides of the square tube [lo, hi]^2 x [zlo, zhi] (axis z), open at both ends, "+" outside.
inline std::vector<Rect> tube_z(int lo, int hi, int zlo, int zhi) {
  std::vector<Rect> out;
  for (int ax = 0; ax < 2; ++ax)
    for (int side = 0; side < 2; ++side) {
      Rect r;
      r.axis = ax;
      r.c = side ? hi : lo;
      const int t1 = (ax + 1) % 3;  // y for x-planes (t1 = 1, t2 = 2), z for y-planes (t1 = 2, t2 = 0)
      if (t1 == 1) {
        r.lo[0] = lo; r.hi[0] = hi; r.lo[1] = zlo; r.hi[1] = zhi;
      } else {
        r.lo[0] = zlo; r.hi[0] = zhi; r.lo[1] = lo; r.hi[1] = hi;
      }
      r.sign = side ? +1 : -1;
      out.push_back(r);
    }
  return out;
}
// The closed surface of the square ring ([lo, hi]^2 minus (ilo, ihi)^2) x [zlo, zhi]: a torus (genus one), "+" outside.
inline std::vector<Rect> torus_shell(int lo, int hi, int ilo, int ihi, int zlo, int zhi) {
  std::vector<Rect> out = tube_z(lo, hi, zlo, zhi);
  for (Rect r : tube_z(ilo, ihi, zlo, zhi)) {
    r.sign = -r.sign;  // the inner tube's "+" side faces the hole
    out.push_back(r);
  }
  for (int side = 0; side < 2; ++side) {
    Rect r;
    r.axis = 2;
    r.c = side ? zhi : zlo;
    r.lo[0] = r.lo[1] = lo;
    r.hi[0] = r.hi[1] = hi;
    r.hole_lo[0] = r.hole_lo[1] = ilo;
    r.hole_hi[0] = r.hole_hi[1] = ihi;
    r.sign = side ? +1 : -1;
    out.push_back(r);
  }
  return out;
}

// The reference point in a tetrahedron of a point given on one of its boundary triangles (barycentric coordinates
// carried through the shared vertices): exact on straight and on conforming curved meshes.
inline mfem::IntegrationPoint tri_to_tet(const mfem::IntegrationPoint& ip, const mfem::Array<int>& bv,
                                         const mfem::Array<int>& ev) {
  const double l[3] = {1 - ip.x - ip.y, ip.x, ip.y};
  double xi[4] = {0, 0, 0, 0};
  for (int i = 0; i < 3; ++i) {
    const int j = ev.Find(bv[i]);
    if (j < 0) {
      check(false, "tri_to_tet: a vertex of the boundary triangle is not a vertex of its element");
      return ip;
    }
    xi[j] += l[i];
  }
  mfem::IntegrationPoint q;
  q.Set3(xi[1], xi[2], xi[3]);
  q.weight = ip.weight;
  return q;
}

inline double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline void cross3(const double* a, const double* b, double* c) {
  c[0] = a[1] * b[2] - a[2] * b[1];
  c[1] = a[2] * b[0] - a[0] * b[2];
  c[2] = a[0] * b[1] - a[1] * b[0];
}

#if defined(MFEM_USE_MPI)
// The engine's sequence on a mesh of make_box: the crack, the partition of the uncracked mesh with the pair fix, the
// uncracked and the cracked ParMesh from the same array, the local pairs. Collective.
struct Setup {
  Box box;
  axmp::surface3d::Crack crack;
  std::vector<int> part;
  axmp::surface3d::PartitionReport report;
  std::unique_ptr<mfem::ParMesh> pm0, pm1;  // uncracked, cracked
  std::vector<axmp::surface3d::LocalPair> pairs;
  std::vector<int> loc2ser;
};
inline std::unique_ptr<Setup> make_setup(const BoxSpec& spec, int nsurf, const std::vector<int>& uncut = {}) {
  auto S = std::make_unique<Setup>();
  S->box = make_box(spec);
  axmp::surface3d::CrackOptions opt;
  for (int k = 0; k < nsurf; ++k) opt.surface_attrs.push_back(spec.groups[k].attr);
  opt.uncut_element_attrs = uncut;
  S->crack = axmp::surface3d::crack_mesh(*S->box.mesh, opt);
  const int np = nranks();
  S->part = axmp::surface3d::partition(*S->box.mesh, S->crack.pairs, np, S->report);
  if (np > 1) {
    S->pm0 = std::make_unique<mfem::ParMesh>(MPI_COMM_WORLD, *S->box.mesh, S->part.data());
    S->pm1 = std::make_unique<mfem::ParMesh>(MPI_COMM_WORLD, *S->crack.mesh, S->part.data());
  } else {
    S->pm0 = std::make_unique<mfem::ParMesh>(MPI_COMM_WORLD, *S->box.mesh);
    S->pm1 = std::make_unique<mfem::ParMesh>(MPI_COMM_WORLD, *S->crack.mesh);
  }
  for (int e = 0; e < S->box.mesh->GetNE(); ++e)
    if (np == 1 || S->part[e] == rank()) S->loc2ser.push_back(e);
  S->pairs = axmp::surface3d::local_pairs(S->crack, np > 1 ? S->part : std::vector<int>(), *S->pm1);
  return S;
}

// x1_e = T1 T0^-1 x0_e on every local element (signs through the vdofs): the values of an ND (or H1) field of the
// uncracked space written into the local vector of the cracked one. The caller restricts the result with the OWNER's
// copy (ParGridFunction::ParallelProject, the restriction R), never with P^T and a count: at ND order >= 2 the rows
// of P for a non-owner's copy of a face shared between ranks are 2 x 2 orientation blocks, not copies.
inline void transformed_copy(const mfem::ParFiniteElementSpace& f0, const mfem::Vector& u0,
                             const mfem::ParFiniteElementSpace& f1, mfem::Vector& u1, bool transform = true) {
  mfem::Array<int> d0, d1;
  mfem::DofTransformation t0, t1;
  mfem::Vector loc;
  for (int e = 0; e < f0.GetNE(); ++e) {
    f0.GetElementVDofs(e, d0, t0);
    f1.GetElementVDofs(e, d1, t1);
    u0.GetSubVector(d0, loc);
    if (transform) {
      t0.InvTransformPrimal(loc);
      t1.TransformPrimal(loc);
    }
    u1.SetSubVector(d1, loc);
  }
}
#endif

}  // namespace ts3t
