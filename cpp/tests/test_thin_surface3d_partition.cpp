// The partition of a cracked 3D mesh (ctest runs it on 1, 2, 4 and 7 ranks):
//  - the fix: every group of elements linked by pairs on the rank of its lowest element, for a partition that splits
//    every pair (the test's own array: the "hook" of the design is the argument of fix_partition), at 2, 4 and 7
//    ranks; the report; determinism; the empty-rank repair and its exact choice; the refusal when no repair exists;
//  - the engine's partition: METIS on the uncracked mesh, exactly today's array without pairs, every pair local with;
//  - on several ranks: the pairs rebuilt on each rank's ParMesh, each pair on exactly one rank, both faces
//    coinciding; a ParMesh whose partition splits a pair is refused on every rank (no rank left waiting);
//  - on several ranks, an interior group that is not a surface lying between ranks with both orientations, so that
//    the local numbering of the boundary elements follows MFEM's rule for both (first element, or second for an odd
//    orientation).
// Everything here is exact.
#include <map>

#include <nlohmann/json.hpp>

#include "axionmultiphysics/core.hpp"
#include "axionmultiphysics/sym_solver.hpp"
#include "thin_surface3d_test_util.hpp"

using namespace ts3t;

#if defined(MFEM_USE_MPI)
namespace s3 = axmp::surface3d;

namespace {

struct DSU {
  std::vector<int> p;
  explicit DSU(int n) : p(n) { std::iota(p.begin(), p.end(), 0); }
  int f(int x) { return p[x] == x ? x : p[x] = f(p[x]); }
  void u(int a, int b) {
    a = f(a);
    b = f(b);
    if (a == b) return;
    if (a < b) p[b] = a; else p[a] = b;  // the root is the smallest member
  }
};

BoxSpec mesh_spec() {
  BoxSpec s;
  s.n = 8;
  s.seed = 101;
  s.jitter = 0.2;
  s.groups = {{10, {plate_x(8, 4, 2, 6)}}, {12, box_shell(1, 7)}};
  return s;
}

std::vector<int> split_every_pair(int ne, int np, const std::vector<s3::Pair>& pairs) {
  std::vector<int> part(ne);
  for (int e = 0; e < ne; ++e) part[e] = e % np;
  for (const s3::Pair& p : pairs) {
    part[p.elem_plus] = 0;
    part[p.elem_minus] = 1;
  }
  return part;
}

// The fix on an array that splits every pair.
void fix_adversarial(const s3::Crack& c, int ne) {
  for (int np : {2, 4, 7}) {
    std::vector<int> part = split_every_pair(ne, np, c.pairs);
    const std::vector<int> before = part;
    s3::PartitionReport rep;
    s3::fix_partition(part, np, c.pairs, rep);
    long split = 0, moved = 0, misplaced = 0;
    for (const s3::Pair& p : c.pairs)
      if (part[p.elem_plus] != part[p.elem_minus]) ++split;
    for (int e = 0; e < ne; ++e)
      if (part[e] != before[e]) ++moved;
    DSU d(ne);
    for (const s3::Pair& p : c.pairs) d.u(p.elem_plus, p.elem_minus);
    std::vector<int> size(ne, 0);
    for (int e = 0; e < ne; ++e) ++size[d.f(e)];
    const int largest = *std::max_element(size.begin(), size.end());
    for (int e = 0; e < ne; ++e)
      if (part[e] != before[d.f(e)]) ++misplaced;
    std::vector<int> cnt(np, 0);
    for (int e = 0; e < ne; ++e) ++cnt[part[e]];
    check(split == 0, "fix on %d ranks: %ld pairs still split", np, split);
    check(rep.pairs_split == static_cast<long>(c.pairs.size()), "fix on %d ranks: pairs_split %ld, expected %zu", np,
          rep.pairs_split, c.pairs.size());
    check(rep.elements_moved == moved && moved > 0, "fix on %d ranks: elements_moved %ld, the arrays differ in %ld",
          np, rep.elements_moved, moved);
    check(rep.largest_group == largest, "fix on %d ranks: largest_group %d, expected %d", np, rep.largest_group,
          largest);
    check(misplaced == 0 && rep.ranks_repaired == 0, "fix on %d ranks: %ld elements not on the rank of their group's "
          "lowest element (repairs %d)", np, misplaced, rep.ranks_repaired);
    check(*std::min_element(cnt.begin(), cnt.end()) > 0, "fix on %d ranks: a rank is empty", np);
    std::vector<int> again = split_every_pair(ne, np, c.pairs);
    s3::PartitionReport rep2;
    s3::fix_partition(again, np, c.pairs, rep2);
    check(again == part, "fix on %d ranks: not deterministic", np);
    note("  fix on %d ranks: %ld pairs split before, %ld elements moved, largest group %d", np, rep.pairs_split,
         rep.elements_moved, rep.largest_group);
  }
}

// The repair: rank 2 holds only elements whose group has a lower element on rank 0, so the fix empties it; the repair
// gives it the group of the lowest element of the rank with most elements (rank 0).
void repair(const s3::Crack& c, int ne) {
  const int np = 3;
  std::vector<int> part(ne, 0);
  for (int e = ne / 2; e < ne; ++e) part[e] = 1;  // rank 1: the upper half (smaller than rank 0 below)
  long on2 = 0;
  for (const s3::Pair& p : c.pairs) {
    const int lo = std::min(p.elem_plus, p.elem_minus), hi = std::max(p.elem_plus, p.elem_minus);
    if (lo < ne / 2 && hi >= ne / 2 && on2 < 3) {
      part[lo] = 0;
      part[hi] = 2;
      ++on2;
    }
  }
  check(on2 > 0, "repair: the mesh has no pair across the middle element number; the case is void");
  for (int e = ne / 2; e < ne; ++e)  // move enough of rank 1 to rank 0 that rank 0 is the largest
    if (e < ne / 2 + ne / 8 && part[e] == 1) part[e] = 0;
  DSU d(ne);
  for (const s3::Pair& p : c.pairs) d.u(p.elem_plus, p.elem_minus);
  // after the move, rank 2 is empty; rank 0 is the largest; its lowest element is 0
  const int g0 = d.f(0);
  s3::PartitionReport rep;
  std::vector<int> fixed = part;
  s3::fix_partition(fixed, np, c.pairs, rep);
  std::vector<int> cnt(np, 0);
  for (int e = 0; e < ne; ++e) ++cnt[fixed[e]];
  long wrong = 0, split = 0;
  for (int e = 0; e < ne; ++e) {
    const bool in_g0 = d.f(e) == g0;
    if (in_g0 != (fixed[e] == 2)) ++wrong;
  }
  for (const s3::Pair& p : c.pairs)
    if (fixed[p.elem_plus] != fixed[p.elem_minus]) ++split;
  check(rep.ranks_repaired == 1, "repair: %d ranks repaired, expected 1", rep.ranks_repaired);
  check(cnt[0] > 0 && cnt[1] > 0 && cnt[2] > 0, "repair: a rank is empty (%d, %d, %d)", cnt[0], cnt[1], cnt[2]);
  check(wrong == 0, "repair: rank 2 did not receive exactly the group of element 0 (%ld elements differ)", wrong);
  check(split == 0, "repair: %ld pairs split", split);
  std::vector<int> again = part;
  s3::PartitionReport rep2;
  s3::fix_partition(again, np, c.pairs, rep2);
  check(again == fixed, "repair: not deterministic");
}

void impossible() {
  std::vector<int> part = {0, 1, 2, 3};
  s3::PartitionReport rep;
  bool thrown = false;
  try {
    s3::fix_partition(part, 5, {}, rep);
  } catch (const axmp::Error& e) {
    thrown = true;
    check(e.code() == s3::kPartitionFailed, "impossible repair: code '%s'", e.code().c_str());
    try {
      check(nlohmann::json::parse(e.details()).value("ranks", 0) == 5, "impossible repair: details.ranks is not 5");
    } catch (const std::exception& x) {
      check(false, "impossible repair: details '%s' are not JSON (%s)", e.details().c_str(), x.what());
    }
  }
  check(thrown, "impossible repair: four elements on five ranks were accepted");
}

void engine_partition(Box& b, const s3::Crack& c) {
  const int ne = b.mesh->GetNE();
  for (int np : {1, 2, 4, 7}) {
    s3::PartitionReport rep;
    std::vector<int> none = s3::partition(*b.mesh, {}, np, rep);
    std::vector<int> metis(ne, 0);
    if (np > 1) {
      std::lock_guard<std::mutex> lock(axmp::metis_mutex());
      int* pp = b.mesh->GeneratePartitioning(np, 1);
      std::copy(pp, pp + ne, metis.begin());
      delete[] pp;
    }
    check(none == metis, "partition on %d ranks without pairs is not METIS's array of the mesh", np);
    s3::PartitionReport rp;
    std::vector<int> with = s3::partition(*b.mesh, c.pairs, np, rp);
    long split = 0;
    for (const s3::Pair& p : c.pairs)
      if (with[p.elem_plus] != with[p.elem_minus]) ++split;
    std::vector<int> cnt(np, 0);
    for (int e = 0; e < ne; ++e) ++cnt[with[e]];
    check(split == 0, "partition on %d ranks: %ld pairs split", np, split);
    check(*std::min_element(cnt.begin(), cnt.end()) > 0, "partition on %d ranks: a rank is empty", np);
    long moved = 0;
    for (int e = 0; e < ne; ++e)
      if (with[e] != metis[e]) ++moved;
    check(rp.elements_moved == moved, "partition on %d ranks: elements_moved %ld, METIS's array differs in %ld", np,
          rp.elements_moved, moved);
    note("  METIS on %d ranks: %ld pairs split, %ld elements moved", np, rp.pairs_split, rp.elements_moved);
  }
}

// On the ranks of this run: local pairs of the fixed partition, and the refusal of a partition that splits pairs.
void ranks(Box& b, const s3::Crack& c) {
  const int np = nranks();
  if (np == 1) return;
  const int ne = b.mesh->GetNE();
  std::vector<int> bad = split_every_pair(ne, np, c.pairs);
  std::vector<int> good = bad;
  s3::PartitionReport rep;
  s3::fix_partition(good, np, c.pairs, rep);
  {
    mfem::ParMesh pm(MPI_COMM_WORLD, *c.mesh, good.data());
    std::vector<s3::LocalPair> lp = s3::local_pairs(c, good, pm);
    const long total = gsuml(static_cast<long>(lp.size()));
    long local_expected = 0;
    for (const s3::Pair& p : c.pairs)
      if (good[p.elem_plus] == rank()) ++local_expected;
    check(static_cast<long>(lp.size()) == local_expected, "local pairs: %zu on this rank, expected %ld", lp.size(),
          local_expected);
    check_all(total == static_cast<long>(c.pairs.size()), "local pairs: %ld over the ranks for %zu pairs", total,
              c.pairs.size());
    long bad_adj = 0;
    double gap = 0;
    for (const s3::LocalPair& p : lp) {
      if (p.bdr_plus < 0 || p.bdr_plus >= pm.GetNBE() || p.bdr_minus < 0 || p.bdr_minus >= pm.GetNBE() ||
          p.elem_plus < 0 || p.elem_plus >= pm.GetNE() || p.elem_minus < 0 || p.elem_minus >= pm.GetNE()) {
        ++bad_adj;
        continue;
      }
      int e, info;
      pm.GetBdrElementAdjacentElement(p.bdr_plus, e, info);
      if (e != p.elem_plus) ++bad_adj;
      pm.GetBdrElementAdjacentElement(p.bdr_minus, e, info);
      if (e != p.elem_minus) ++bad_adj;
      mfem::Array<int> vp, vm;
      pm.GetBdrElementVertices(p.bdr_plus, vp);
      pm.GetBdrElementVertices(p.bdr_minus, vm);
      for (int i = 0; i < 3; ++i) {
        const int j = p.perm[i];
        if (j < 0 || j > 2) {
          ++bad_adj;
          continue;
        }
        for (int k = 0; k < 3; ++k) gap = std::max(gap, std::fabs(pm.GetVertex(vp[i])[k] - pm.GetVertex(vm[j])[k]));
      }
    }
    check(bad_adj == 0, "local pairs: %ld entries with wrong indices or elements", bad_adj);
    check(gap <= 1e-12, "local pairs: the two faces of a pair are %.3e apart", gap);
  }
  {
    mfem::ParMesh pm(MPI_COMM_WORLD, *c.mesh, bad.data());
    int thrown = 0;
    try {
      (void)s3::local_pairs(c, bad, pm);
    } catch (const axmp::Error&) {
      thrown = 1;
    }
    const long all = gsuml(thrown);
    check_all(all == np, "a partition that splits pairs: refused on %ld of %d ranks", all, np);
  }
}

// An interior group that is not a surface, z = 4, in two halves of opposite orientation ("+" up for x in [0, 4], down
// for x in [4, 8]), with the plate x = 4 as the surface, and a partition along z = 4 (even ranks below, odd ranks
// above, by the element's y cell): every face of the group lies between two ranks, with odd and even orientations, so
// the rank that owns it is its face's first element for some and the second for others (ParMesh::BuildLocalBoundary).
// local_pairs numbers the local boundary elements by that rule and checks itself against the ParMesh: it must not
// throw, and its pairs must be the right ones.
void interior_group_across_ranks() {
  const int np = nranks();
  if (np == 1) return;
  const int n = 8;
  BoxSpec s;
  s.n = n;
  s.seed = 107;
  s.jitter = 0.2;
  Rect below, above;
  below.axis = above.axis = 2;
  below.c = above.c = 4;
  below.lo[0] = 0;
  below.hi[0] = 4;
  above.lo[0] = 4;
  above.hi[0] = 8;
  below.lo[1] = above.lo[1] = 0;
  below.hi[1] = above.hi[1] = n;
  above.sign = -1;
  s.groups = {{10, {plate_x(n, 4, 2, 6)}}, {7, {below, above}}};
  Box b = make_box(s);
  s3::CrackOptions opt;
  opt.surface_attrs = {10};
  s3::Crack c = s3::crack_mesh(*b.mesh, opt);
  const int ne = b.mesh->GetNE();
  const int nb = (np + 1) / 2, na = np / 2;
  std::vector<int> part(ne);
  mfem::Array<int> v;
  for (int e = 0; e < ne; ++e) {
    b.mesh->GetElementVertices(e, v);
    double cy = 0, cz = 0;
    for (int i : v) {
      cy += lat_of(b, i)[1] / 4.0;
      cz += lat_of(b, i)[2] / 4.0;
    }
    const int ycell = std::min(n - 1, static_cast<int>(cy));
    part[e] = cz < 4 ? 2 * (ycell * nb / n) : 2 * (ycell * na / n) + 1;
  }
  s3::PartitionReport rep;
  s3::fix_partition(part, np, c.pairs, rep);
  check_all(rep.pairs_split == 0 && rep.elements_moved == 0 && rep.ranks_repaired == 0,
            "interior group: the partition along z = 4 split %ld pairs, moved %ld elements, repaired %d ranks",
            rep.pairs_split, rep.elements_moved, rep.ranks_repaired);
  long odd = 0, even = 0;
  for (int i = 0; i < c.mesh->GetNBE(); ++i) {
    if (c.mesh->GetBdrAttribute(i) != 7) continue;
    int f = -1, o = 0, e1 = -1, e2 = -1;
    c.mesh->GetBdrElementFace(i, &f, &o);
    c.mesh->GetFaceElements(f, &e1, &e2);
    if (e2 < 0 || part[e1] == part[e2]) continue;
    if (o % 2)
      ++odd;
    else
      ++even;
  }
  check_all(odd > 0 && even > 0, "interior group: %ld faces of odd and %ld of even orientation between ranks", odd,
            even);
  mfem::ParMesh pm(MPI_COMM_WORLD, *c.mesh, part.data());
  const std::vector<s3::LocalPair> lp = s3::local_pairs(c, part, pm);
  long local_expected = 0;
  for (const s3::Pair& p : c.pairs)
    if (part[p.elem_plus] == rank()) ++local_expected;
  long bad = static_cast<long>(lp.size()) == local_expected ? 0 : 1;
  for (const s3::LocalPair& p : lp) {
    int e = -1, info = 0;
    pm.GetBdrElementAdjacentElement(p.bdr_plus, e, info);
    if (e != p.elem_plus || pm.GetBdrAttribute(p.bdr_plus) != 10) ++bad;
    pm.GetBdrElementAdjacentElement(p.bdr_minus, e, info);
    if (e != p.elem_minus || pm.GetBdrAttribute(p.bdr_minus) != c.minus_attrs[0]) ++bad;
  }
  check(bad == 0, "interior group: %ld wrong local pairs (%zu local, %ld expected)", bad, lp.size(), local_expected);
  note("  interior group between %d ranks: %ld faces of odd and %ld of even orientation; %ld local pairs in all", np,
       odd, even, gsuml(static_cast<long>(lp.size())));
}

}  // namespace
#endif

int main(int argc, char** argv) {
#if !defined(MFEM_USE_MPI)
  std::printf("SKIP: test_thin_surface3d_partition needs an MPI build\n");
  return 77;
#else
  mfem::Mpi::Init(argc, argv);
  mfem::Hypre::Init();
  check_expected_ranks();
  try {
    note("test_thin_surface3d_partition on %d rank(s)", nranks());
    Box b = make_box(mesh_spec());
    s3::CrackOptions opt;
    opt.surface_attrs = {10, 12};
    s3::Crack c = s3::crack_mesh(*b.mesh, opt);
    const int ne = b.mesh->GetNE();
    fix_adversarial(c, ne);
    repair(c, ne);
    impossible();
    engine_partition(b, c);
    ranks(b, c);
    interior_group_across_ranks();
  } catch (const std::exception& e) {
    check(false, "exception: %s", e.what());
  }
  return finish("test_thin_surface3d_partition");
#endif
}
