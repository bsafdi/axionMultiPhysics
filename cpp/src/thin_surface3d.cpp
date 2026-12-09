// Thin surfaces in the 3D static engine: the crack, the partition, the face pairs, the tied gradient, the guard and the
// jump correction of the preconditioner (thin_surface3d.hpp).
#include "thin_surface3d.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <string>
#include <utility>

#include <nlohmann/json.hpp>

#include "axionmultiphysics/core.hpp"
#include "axionmultiphysics/sym_solver.hpp"

namespace axmp {
namespace surface3d {

namespace {

// Disjoint sets whose representative is the lowest index of its set (path halving).
struct LowestRootSets {
  std::vector<int> parent;
  explicit LowestRootSets(int n) : parent(n) { std::iota(parent.begin(), parent.end(), 0); }
  int find(int x) {
    while (parent[x] != x) x = parent[x] = parent[parent[x]];
    return x;
  }
  void join(int a, int b) {
    a = find(a);
    b = find(b);
    if (a == b) return;
    if (a < b)
      parent[b] = a;
    else
      parent[a] = b;
  }
};

void cross3(const double* a, const double* b, double* c) {
  c[0] = a[1] * b[2] - a[2] * b[1];
  c[1] = a[2] * b[0] - a[0] * b[2];
  c[2] = a[0] * b[1] - a[1] * b[0];
}
double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
std::pair<int, int> edge_key(int a, int b) { return a < b ? std::make_pair(a, b) : std::make_pair(b, a); }

// Sign of the side of the plane of triangle (x0, x1, x2) that x lies on, along (x1 - x0) x (x2 - x0).
double side_of(const double* x0, const double* x1, const double* x2, const double* x) {
  double a[3], b[3], n[3], d[3];
  for (int k = 0; k < 3; ++k) {
    a[k] = x1[k] - x0[k];
    b[k] = x2[k] - x0[k];
    d[k] = x[k] - x0[k];
  }
  cross3(a, b, n);
  return dot3(d, n);
}

// The point of the "-" reference triangle that coincides with point ip of the "+" one: barycentric coordinate i of
// the "+" triangle is coordinate perm[i] of the "-" one.
mfem::IntegrationPoint permuted_point(const mfem::IntegrationPoint& ip, const std::array<int, 3>& perm) {
  const double l[3] = {1 - ip.x - ip.y, ip.x, ip.y};
  double m[3];
  for (int i = 0; i < 3; ++i) m[perm[i]] = l[i];
  mfem::IntegrationPoint q;
  q.Set2(m[1], m[2]);
  q.weight = ip.weight;
  return q;
}

// The point of a tetrahedron's reference element at the point ip of one of its faces (face vertices bv, element
// vertices ev): the barycentric coordinates carry over vertex by vertex.
mfem::IntegrationPoint face_to_element_point(const mfem::IntegrationPoint& ip, const mfem::Array<int>& bv,
                                             const mfem::Array<int>& ev) {
  const double l[3] = {1 - ip.x - ip.y, ip.x, ip.y};
  double xi[4] = {0, 0, 0, 0};
  for (int i = 0; i < 3; ++i) {
    const int j = ev.Find(bv[i]);
    AXMP_REQUIRE(j >= 0, "internal: a face vertex that is not a vertex of its element");
    xi[j] += l[i];
  }
  mfem::IntegrationPoint q;
  q.Set3(xi[1], xi[2], xi[3]);
  q.weight = ip.weight;
  return q;
}

// Unit normal (J0 x J1) / |J0 x J1| of a boundary element's transformation at its current point.
void face_normal(mfem::ElementTransformation& T, double n[3]) {
  const mfem::DenseMatrix& J = T.Jacobian();
  const double a[3] = {J(0, 0), J(1, 0), J(2, 0)}, b[3] = {J(0, 1), J(1, 1), J(2, 1)};
  cross3(a, b, n);
  const double s = std::sqrt(dot3(n, n));
  for (int k = 0; k < 3; ++k) n[k] /= s;
}

// The vertex of tetrahedron e of `m` that is not a vertex of boundary element be (one of its faces).
const double* opposite_vertex(mfem::Mesh& m, int e, int be) {
  mfem::Array<int> ev, bv;
  m.GetElementVertices(e, ev);
  m.GetBdrElementVertices(be, bv);
  for (int v : ev)
    if (bv.Find(v) < 0) return m.GetVertex(v);
  throw Error("internal: a boundary face of a thin surface that is not a face of its element");
}

void sum_over_ranks(double* v, int n, MPI_Comm comm) { MPI_Allreduce(MPI_IN_PLACE, v, n, MPI_DOUBLE, MPI_SUM, comm); }

}  // namespace

// ------------------------------------------------------------------ the crack

Crack crack_mesh(mfem::Mesh& M, const CrackOptions& opt) {
  AXMP_REQUIRE(M.Dimension() == 3 && M.SpaceDimension() == 3 && !M.Nonconforming(),
               "internal: thin surfaces need a conforming 3D mesh");
  const int nv = M.GetNV(), ne = M.GetNE(), nbe = M.GetNBE();
  for (int e = 0; e < ne; ++e)
    AXMP_REQUIRE(M.GetElementType(e) == mfem::Element::TETRAHEDRON, "internal: thin surfaces need a tetrahedral mesh");
  Crack C;
  std::map<int, int> surface_of_attr;
  for (size_t k = 0; k < opt.surface_attrs.size(); ++k) {
    AXMP_REQUIRE(surface_of_attr.emplace(opt.surface_attrs[k], static_cast<int>(k)).second,
                 "internal: one boundary attribute given for two thin surfaces");
  }
  const std::set<int> uncut(opt.uncut_element_attrs.begin(), opt.uncut_element_attrs.end());
  // the "-" attributes: above every attribute in use, never the outer boundary (901) or the shell's (898)
  int amax = 0;
  for (int e = 0; e < ne; ++e) amax = std::max(amax, M.GetAttribute(e));
  for (int b = 0; b < nbe; ++b) amax = std::max(amax, M.GetBdrAttribute(b));
  int next = amax + 1;
  for (size_t k = 0; k < opt.surface_attrs.size(); ++k) {
    while (next == 898 || next == 901) ++next;
    C.minus_attrs.push_back(next++);
  }

  // 1. The cracked faces and their sides. "+" is the element on the side the boundary element's normal
  // (x1 - x0) x (x2 - x0) points to; a face between two elements of one superconducting region stays whole.
  std::vector<char> cracked_face(M.GetNumFaces(), 0);
  std::vector<int> be_plus(nbe, -1), be_minus(nbe, -1), be_surface(nbe, -1);
  mfem::Array<int> v, fv, faces, ori;
  int ncracked = 0;
  for (int be = 0; be < nbe; ++be) {
    const auto it = surface_of_attr.find(M.GetBdrAttribute(be));
    if (it == surface_of_attr.end()) continue;
    const int f = M.GetBdrElementFaceIndex(be);
    int e1 = -1, e2 = -1;
    M.GetFaceElements(f, &e1, &e2);
    if (e2 < 0) {
      M.GetBdrElementVertices(be, v);
      const double* x = M.GetVertex(v[0]);
      throw Error(strcat("a face of a thin surface (boundary attribute ", it->first,
                         ") lies on the boundary of the mesh, near (", x[0], ", ", x[1], ", ", x[2],
                         "): a thin surface must be inside the domain"),
                  "", "Keep the surface inside the meshed domain; a layer on the outer boundary is not a thin surface.");
    }
    AXMP_REQUIRE(!cracked_face[f], "internal: two boundary elements of thin surfaces on one face");
    if (uncut.count(M.GetAttribute(e1)) && M.GetAttribute(e1) == M.GetAttribute(e2)) {
      ++C.uncracked_faces;
      continue;
    }
    M.GetBdrElementVertices(be, v);
    const double s = side_of(M.GetVertex(v[0]), M.GetVertex(v[1]), M.GetVertex(v[2]), opposite_vertex(M, e1, be));
    AXMP_REQUIRE(s != 0, "internal: a degenerate element on a thin surface");
    be_plus[be] = s > 0 ? e1 : e2;
    be_minus[be] = s > 0 ? e2 : e1;
    be_surface[be] = it->second;
    cracked_face[f] = 1;
    ++ncracked;
  }

  // 2. Fans: the elements around each vertex of a cracked face, in classes connected through faces that are not
  // cracked. One class: a rim vertex, single; k classes: k copies, the class of the lowest element first.
  std::unique_ptr<mfem::Table> v2e(M.GetVertexToElementTable());
  std::vector<char> on_surface(nv, 0);
  for (int f = 0; f < M.GetNumFaces(); ++f)
    if (cracked_face[f]) {
      M.GetFaceVertices(f, fv);
      for (int i : fv) on_surface[i] = 1;
    }
  std::vector<int> copies(nv, 1);
  std::vector<std::vector<std::pair<int, int>>> class_of(nv);  // (element, class), sorted by element
  for (int vv = 0; vv < nv; ++vv) {
    if (!on_surface[vv]) continue;
    std::vector<int> el(v2e->GetRow(vv), v2e->GetRow(vv) + v2e->RowSize(vv));
    std::sort(el.begin(), el.end());
    const int m = static_cast<int>(el.size());
    LowestRootSets sets(m);
    for (int a = 0; a < m; ++a) {
      M.GetElementFaces(el[a], faces, ori);
      for (int f : faces) {
        if (cracked_face[f]) continue;
        M.GetFaceVertices(f, fv);
        if (fv.Find(vv) < 0) continue;
        int e1 = -1, e2 = -1;
        M.GetFaceElements(f, &e1, &e2);
        const int other = (e1 == el[a]) ? e2 : e1;
        if (other < 0) continue;
        sets.join(a, static_cast<int>(std::lower_bound(el.begin(), el.end(), other) - el.begin()));
      }
    }
    std::vector<int> id(m, -1);
    int nclass = 0;
    for (int a = 0; a < m; ++a) {
      const int r = sets.find(a);
      if (id[r] < 0) id[r] = nclass++;
      class_of[vv].push_back({el[a], id[r]});
    }
    copies[vv] = nclass;
  }

  // 3. Order-preserving numbering: the copies of input vertex i directly after it, so that every element keeps the
  // relative order of its vertices (and with it the orientations of its edges and faces).
  std::vector<int> first(nv + 1, 0);
  for (int i = 0; i < nv; ++i) first[i + 1] = first[i] + copies[i];
  auto copy_of = [&](int vv, int e) {
    if (copies[vv] == 1) return first[vv];
    const auto& cl = class_of[vv];
    const auto it = std::lower_bound(cl.begin(), cl.end(), std::make_pair(e, -1));
    AXMP_REQUIRE(it != cl.end() && it->first == e, "internal: an element that is not in its vertex's fan");
    return first[vv] + it->second;
  };

  // 4. Under-resolution: MFEM identifies an edge by its two vertices, so the two sides of an interior edge of the
  // cracked faces (an edge of two or more of them) are separated only if one of its vertices has different copies on
  // the two sides; a face whose three vertices are single is not separated either.
  std::map<std::pair<int, int>, int> faces_of_edge;
  for (int be = 0; be < nbe; ++be) {
    if (be_plus[be] < 0) continue;
    M.GetBdrElementVertices(be, v);
    for (int i = 0; i < 3; ++i) faces_of_edge[edge_key(v[i], v[(i + 1) % 3])]++;
  }
  std::set<std::pair<int, int>> unseparated;
  for (int be = 0; be < nbe; ++be) {
    if (be_plus[be] < 0) continue;
    M.GetBdrElementVertices(be, v);
    bool same[3];
    for (int i = 0; i < 3; ++i) same[i] = copy_of(v[i], be_plus[be]) == copy_of(v[i], be_minus[be]);
    const bool whole_face = same[0] && same[1] && same[2];
    for (int i = 0; i < 3; ++i) {
      const int j = (i + 1) % 3;
      const auto key = edge_key(v[i], v[j]);
      if (same[i] && same[j] && (whole_face || faces_of_edge[key] >= 2)) unseparated.insert(key);
    }
  }
  if (!unseparated.empty()) {
    const auto e0 = *unseparated.begin();
    const double *a = M.GetVertex(e0.first), *b = M.GetVertex(e0.second);
    const double x[3] = {0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])};
    const nlohmann::json details = {{"edges", unseparated.size()}, {"location", {x[0], x[1], x[2]}}};
    throw Error(strcat("a thin surface is under-resolved: ", unseparated.size(),
                       " interior edge(s) of its faces join two vertices that the surface does not split (both on its "
                       "rim, or where surfaces touch), so the two sides of the surface stay joined there; one is near (",
                       x[0], ", ", x[1], ", ", x[2], ")"),
                "",
                "Refine the surface's mesh near that location (a smaller surface mesh size), so that no face of the "
                "surface has an edge inside the surface between two vertices of its rim.",
                kUnderresolved, details.dump());
  }

  // 5. The cracked mesh: the input elements in their order, attributes and vertex order; every cracked face becomes a
  // "+" boundary element (the surface's attribute, the "+" element's copies) followed by a "-" one; every other
  // boundary element takes its element's copies (the same on both sides of a face that is not cracked).
  const int nv1 = first[nv];
  C.mesh = std::make_unique<mfem::Mesh>(3, nv1, ne, nbe + ncracked, 3);
  mfem::Mesh& N = *C.mesh;
  C.vertex_origin.resize(nv1);
  for (int i = 0; i < nv; ++i)
    for (int q = 0; q < copies[i]; ++q) {
      N.AddVertex(M.GetVertex(i));
      C.vertex_origin[first[i] + q] = i;
    }
  for (int e = 0; e < ne; ++e) {
    M.GetElementVertices(e, v);
    int w[4];
    for (int i = 0; i < 4; ++i) w[i] = copy_of(v[i], e);
    N.AddTet(w, M.GetAttribute(e));
  }
  std::vector<std::array<int, 3>> pair_bdr;  // (bdr_plus, bdr_minus, input boundary element)
  for (int be = 0; be < nbe; ++be) {
    M.GetBdrElementVertices(be, v);
    int w[3];
    if (be_plus[be] >= 0) {
      for (int i = 0; i < 3; ++i) w[i] = copy_of(v[i], be_plus[be]);
      const int bp = N.AddBdrTriangle(w, opt.surface_attrs[be_surface[be]]);
      for (int i = 0; i < 3; ++i) w[i] = copy_of(v[i], be_minus[be]);
      const int bm = N.AddBdrTriangle(w, C.minus_attrs[be_surface[be]]);
      pair_bdr.push_back({bp, bm, be});
    } else {
      int e = -1, info = 0;
      M.GetBdrElementAdjacentElement(be, e, info);
      for (int i = 0; i < 3; ++i) w[i] = copy_of(v[i], e);
      N.AddBdrTriangle(w, M.GetBdrAttribute(be));
    }
  }
  // no refinement marking (the input's, made at its load, is kept through the vertex order) and no reordering;
  // Finalize orients every true boundary face outward of its element
  N.FinalizeTopology(false);
  N.Finalize(false, false);

  // 6. Curved meshes: the nodes in the input's space, copied element by element (an element's local nodes are the same
  // points in both meshes).
  if (const mfem::GridFunction* X0 = M.GetNodes()) {
    const mfem::FiniteElementSpace* f0 = X0->FESpace();
    mfem::FiniteElementCollection* fec = mfem::FiniteElementCollection::New(f0->FEColl()->Name());
    N.SetNodalFESpace(new mfem::FiniteElementSpace(&N, fec, f0->GetVDim(), f0->GetOrdering()));
    N.GetNodes()->MakeOwner(fec);
    mfem::GridFunction& X1 = *N.GetNodes();
    const mfem::FiniteElementSpace* f1 = X1.FESpace();
    mfem::Array<int> d0, d1;
    mfem::Vector loc;
    for (int e = 0; e < ne; ++e) {
      f0->GetElementVDofs(e, d0);
      f1->GetElementVDofs(e, d1);
      AXMP_REQUIRE(d0.Size() == d1.Size(), "internal: node spaces of the cracked mesh differ");
      X0->GetSubVector(d0, loc);
      X1.SetSubVector(d1, loc);
    }
    N.NodesUpdated();
  }

  // 7. The pairs, in the order of the input boundary elements, with their vertex correspondence (after Finalize).
  mfem::Array<int> vp, vm;
  for (const auto& t : pair_bdr) {
    Pair P;
    P.bdr_plus = t[0];
    P.bdr_minus = t[1];
    P.elem_plus = be_plus[t[2]];
    P.elem_minus = be_minus[t[2]];
    P.surface = be_surface[t[2]];
    N.GetBdrElementVertices(P.bdr_plus, vp);
    N.GetBdrElementVertices(P.bdr_minus, vm);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        if (C.vertex_origin[vm[j]] == C.vertex_origin[vp[i]]) P.perm[i] = j;
    AXMP_REQUIRE(P.perm[0] >= 0 && P.perm[1] >= 0 && P.perm[2] >= 0, "internal: a pair without a vertex correspondence");
    C.pairs.push_back(P);
  }
  return C;
}

// ------------------------------------------------------------------ the partition

void fix_partition(std::vector<int>& part, int nranks, const std::vector<Pair>& pairs, PartitionReport& rep) {
  const int ne = static_cast<int>(part.size());
  AXMP_REQUIRE(nranks >= 1, "internal: fix_partition needs a rank count");
  for (int r : part) AXMP_REQUIRE(r >= 0 && r < nranks, "internal: a partition entry outside the rank range");
  const std::vector<int> input = part;
  rep = PartitionReport();
  LowestRootSets groups(ne);
  for (const Pair& p : pairs) {
    AXMP_REQUIRE(p.elem_plus >= 0 && p.elem_plus < ne && p.elem_minus >= 0 && p.elem_minus < ne,
                 "internal: a pair element outside the partition");
    if (part[p.elem_plus] != part[p.elem_minus]) ++rep.pairs_split;
    groups.join(p.elem_plus, p.elem_minus);
  }
  std::vector<int> size(ne, 0);
  for (int e = 0; e < ne; ++e) size[groups.find(e)]++;
  for (int e = 0; e < ne; ++e) rep.largest_group = std::max(rep.largest_group, size[e]);
  // each group to the rank of its lowest element (its representative)
  for (int e = 0; e < ne; ++e) part[e] = input[groups.find(e)];
  // repair: an empty rank receives the group of the lowest element of the largest rank (the lowest such rank)
  for (int round = 0; round < nranks; ++round) {
    std::vector<int> count(nranks, 0);
    for (int e = 0; e < ne; ++e) count[part[e]]++;
    int empty = -1, largest = 0;
    for (int r = 0; r < nranks; ++r) {
      if (count[r] == 0 && empty < 0) empty = r;
      if (count[r] > count[largest]) largest = r;
    }
    if (empty < 0) break;
    int lowest = -1;
    for (int e = 0; e < ne && lowest < 0; ++e)
      if (part[e] == largest) lowest = e;
    const int root = lowest >= 0 ? groups.find(lowest) : -1;
    if (root < 0 || size[root] >= count[largest]) {
      const nlohmann::json details = {{"ranks", nranks}};
      throw Error(strcat("the partition cannot keep the two faces of every thin-surface pair on one MPI rank and give "
                         "each of the ",
                         nranks, " ranks elements"),
                  "", "Run with fewer MPI ranks.", kPartitionFailed, details.dump());
    }
    for (int e = 0; e < ne; ++e)
      if (groups.find(e) == root) part[e] = empty;
    ++rep.ranks_repaired;
  }
  for (int e = 0; e < ne; ++e)
    if (part[e] != input[e]) ++rep.elements_moved;
}

std::vector<int> partition(mfem::Mesh& uncracked, const std::vector<Pair>& pairs, int nranks, PartitionReport& rep) {
  const int ne = uncracked.GetNE();
  std::vector<int> part(ne, 0);
  rep = PartitionReport();
  if (nranks <= 1) return part;
  {  // METIS swaps process-wide signal handlers: under the lock every METIS call takes (sym_solver.hpp)
    std::lock_guard<std::mutex> lock(axmp::metis_mutex());
    int* p = uncracked.GeneratePartitioning(nranks, 1);
    std::copy(p, p + ne, part.begin());
    delete[] p;
  }
  if (!pairs.empty()) fix_partition(part, nranks, pairs, rep);
  return part;
}

// ------------------------------------------------------------------ pairs on a ParMesh

std::vector<LocalPair> local_pairs(const Crack& c, const std::vector<int>& part, mfem::ParMesh& pm) {
  mfem::Mesh& M = *c.mesh;
  int rank = 0;
  MPI_Comm_rank(pm.GetComm(), &rank);
  auto local = [&](int e) { return part.empty() || part[e] == rank; };
  // ParMesh keeps the serial order of the elements and of the boundary elements a rank owns; a boundary element
  // belongs to the rank of its face's first element, or of its second for an odd orientation (pmesh.cpp,
  // ParMesh::BuildLocalBoundary)
  std::vector<int> local_bdr(M.GetNBE(), -1), local_elem(M.GetNE(), -1);
  int count = 0;
  for (int i = 0; i < M.GetNBE(); ++i) {
    int face = -1, o = 0, e1 = -1, e2 = -1;
    M.GetBdrElementFace(i, &face, &o);
    M.GetFaceElements(face, &e1, &e2);
    if (local((o % 2 == 0 || e2 < 0) ? e1 : e2)) local_bdr[i] = count++;
  }
  double problems[2] = {count == pm.GetNBE() ? 0.0 : 1.0, 0.0};  // numbering, split pairs
  count = 0;
  for (int e = 0; e < M.GetNE(); ++e)
    if (local(e)) local_elem[e] = count++;
  if (count != pm.GetNE()) problems[0] = 1;
  std::vector<LocalPair> out;
  for (const Pair& sp : c.pairs) {
    const bool plus = local(sp.elem_plus), minus = local(sp.elem_minus);
    if (plus != minus) {
      problems[1] += 1;
      continue;
    }
    if (!plus || problems[0] > 0) continue;
    LocalPair p;
    p.bdr_plus = local_bdr[sp.bdr_plus];
    p.bdr_minus = local_bdr[sp.bdr_minus];
    p.elem_plus = local_elem[sp.elem_plus];
    p.elem_minus = local_elem[sp.elem_minus];
    p.surface = sp.surface;
    p.perm = sp.perm;
    // each boundary element of the pair is a face of its own element only
    if (p.bdr_plus < 0 || p.bdr_minus < 0 || p.bdr_plus >= pm.GetNBE() || p.bdr_minus >= pm.GetNBE()) {
      problems[0] = 1;
      continue;
    }
    int e = -1, info = 0;
    pm.GetBdrElementAdjacentElement(p.bdr_plus, e, info);
    if (e != p.elem_plus) problems[0] = 1;
    pm.GetBdrElementAdjacentElement(p.bdr_minus, e, info);
    if (e != p.elem_minus) problems[0] = 1;
    out.push_back(p);
  }
  sum_over_ranks(problems, 2, pm.GetComm());  // every rank throws, or none
  AXMP_REQUIRE(problems[0] == 0, "internal: the local numbering of the thin-surface pairs does not match the ParMesh");
  AXMP_REQUIRE(problems[1] == 0,
               strcat("internal: ", static_cast<long>(problems[1]),
                      " pair(s) of thin-surface faces split across MPI ranks (the partition was not fixed)"));
  return out;
}

void for_each_pair_trace(mfem::ParFiniteElementSpace& fes, const std::vector<LocalPair>& pairs, int quad_order,
                         const std::function<void(const PairTrace&)>& f) {
  mfem::ParMesh& pm = *fes.GetParMesh();
  mfem::DofTransformation dt[2];
  mfem::IsoparametricTransformation T[2];
  mfem::DenseMatrix curl[2];
  const mfem::IntegrationRule& ir = mfem::IntRules.Get(mfem::Geometry::TRIANGLE, quad_order);
  mfem::Array<int> bv;
  mfem::Vector xp(3);
  PairTrace t;
  for (size_t k = 0; k < pairs.size(); ++k) {
    const LocalPair& P = pairs[k];
    const int bdr[2] = {P.bdr_plus, P.bdr_minus};
    t.pair = static_cast<int>(k);
    const mfem::FiniteElement* fe[2];
    for (int s = 0; s < 2; ++s) {
      fes.GetBdrElementVDofs(bdr[s], t.vdofs[s], dt[s]);
      fe[s] = fes.GetBE(bdr[s]);
      pm.GetBdrElementTransformation(bdr[s], &T[s]);
    }
    // n from "-" into "+": the "+" face's orientation, signed so that it points to the "+" element's opposite vertex
    pm.GetBdrElementVertices(P.bdr_plus, bv);
    const double side = side_of(pm.GetVertex(bv[0]), pm.GetVertex(bv[1]), pm.GetVertex(bv[2]),
                                opposite_vertex(pm, P.elem_plus, P.bdr_plus));
    const double sign_plus = side > 0 ? 1.0 : -1.0;
    t.points.resize(ir.GetNPoints());
    for (int q = 0; q < ir.GetNPoints(); ++q) {
      PairTrace::Point& s = t.points[q];
      s.ip[0] = ir.IntPoint(q);
      s.ip[1] = permuted_point(s.ip[0], P.perm);
      double nface[2][3];
      for (int side_i = 0; side_i < 2; ++side_i) {
        T[side_i].SetIntPoint(&s.ip[side_i]);
        face_normal(T[side_i], nface[side_i]);
      }
      T[0].Transform(s.ip[0], xp);
      for (int i = 0; i < 3; ++i) {
        s.x[i] = xp(i);
        s.n[i] = sign_plus * nface[0][i];
      }
      const double sign[2] = {sign_plus, dot3(s.n, nface[1]) > 0 ? 1.0 : -1.0};
      for (int side_i = 0; side_i < 2; ++side_i) {
        const int nd = fe[side_i]->GetDof();
        s.trace[side_i].SetSize(nd, 3);
        curl[side_i].SetSize(nd, 1);
        // the tangential trace in 3D, and the surface curl along the face's own normal (J0 x J1) / |J0 x J1|
        fe[side_i]->CalcVShape(T[side_i], s.trace[side_i]);
        fe[side_i]->CalcPhysCurlShape(T[side_i], curl[side_i]);
        if (!dt[side_i].IsIdentity()) {
          dt[side_i].TransformDualCols(s.trace[side_i]);
          dt[side_i].TransformDualCols(curl[side_i]);
        }
        s.bn[side_i].SetSize(nd);
        for (int i = 0; i < nd; ++i) s.bn[side_i](i) = sign[side_i] * curl[side_i](i, 0);
      }
      s.weight = s.ip[0].weight * T[0].Weight();
    }
    f(t);
  }
}

void add_pair_form(mfem::ParFiniteElementSpace& fes, const std::vector<LocalPair>& pairs, const PairCoefficients& c,
                   mfem::SparseMatrix& local) {
  const int order = fes.GetMaxElementOrder();
  mfem::DenseMatrix Me, J;
  mfem::Vector Bp, Bm;
  mfem::Array<int> vd;
  for_each_pair_trace(fes, pairs, 2 * order + 1, [&](const PairTrace& t) {
    const int k = pairs[t.pair].surface;
    AXMP_REQUIRE(k >= 0 && k < static_cast<int>(c.jump.size()) && k < static_cast<int>(c.normal_plus.size()) &&
                     k < static_cast<int>(c.normal_minus.size()),
                 "internal: no pair-form coefficient for a thin surface");
    const int np = t.vdofs[0].Size(), nm = t.vdofs[1].Size(), n = np + nm;
    Me.SetSize(n);
    Me = 0.0;
    J.SetSize(n, 3);
    Bp.SetSize(n);
    Bm.SetSize(n);
    for (const auto& s : t.points) {
      // the jump [v]_t = v_t,+ - v_t,- and the two normal curls, over the unknowns of both faces
      Bp = 0.0;
      Bm = 0.0;
      for (int i = 0; i < np; ++i) {
        for (int q = 0; q < 3; ++q) J(i, q) = s.trace[0](i, q);
        Bp(i) = s.bn[0](i);
      }
      for (int i = 0; i < nm; ++i) {
        for (int q = 0; q < 3; ++q) J(np + i, q) = -s.trace[1](i, q);
        Bm(np + i) = s.bn[1](i);
      }
      mfem::AddMult_a_AAt(s.weight * c.jump[k], J, Me);
      mfem::AddMult_a_VVt(s.weight * c.normal_plus[k], Bp, Me);
      mfem::AddMult_a_VVt(s.weight * c.normal_minus[k], Bm, Me);
    }
    vd.SetSize(n);
    for (int i = 0; i < np; ++i) vd[i] = t.vdofs[0][i];
    for (int i = 0; i < nm; ++i) vd[np + i] = t.vdofs[1][i];
    local.AddSubMatrix(vd, vd, Me, 0);  // signed vdofs, as BilinearForm::Assemble adds element matrices
  });
}

// ------------------------------------------------------------------ potentials single-valued across the surfaces

std::unique_ptr<mfem::HypreParMatrix> h1_injection(mfem::ParFiniteElementSpace& h1_uncracked,
                                                   mfem::ParFiniteElementSpace& h1_cracked) {
  AXMP_REQUIRE(h1_uncracked.GetNE() == h1_cracked.GetNE() && h1_uncracked.GetVDim() == 1 &&
                   h1_cracked.GetVDim() == 1 &&
                   h1_uncracked.GetMaxElementOrder() == h1_cracked.GetMaxElementOrder(),
               "internal: the H1 injection needs two scalar spaces of one order on one partition");
  // element by element: each local DOF of the cracked space takes the value of the uncracked DOF at the same local
  // position of an element containing it ("set": every element gives the same value; H1 unknowns carry no sign)
  mfem::SparseMatrix E(h1_cracked.GetVSize(), h1_uncracked.GetVSize());
  mfem::Array<int> d0, d1;
  for (int e = 0; e < h1_uncracked.GetNE(); ++e) {
    h1_uncracked.GetElementDofs(e, d0);
    h1_cracked.GetElementDofs(e, d1);
    AXMP_REQUIRE(d0.Size() == d1.Size(), "internal: H1 elements of the two meshes differ");
    for (int k = 0; k < d0.Size(); ++k) E.Set(d1[k], d0[k], 1.0);
  }
  E.Finalize();
  // true DOFs to true DOFs: the owner's copy on the range side (the restriction R, which selects; P^T would sum the
  // copies of shared DOFs), the prolongation P on the domain side, as ParDiscreteLinearOperator::ParallelAssemble
  const mfem::SparseMatrix* R = h1_cracked.GetRestrictionMatrix();
  AXMP_REQUIRE(R != nullptr, "internal: the cracked H1 space has no restriction");
  std::unique_ptr<mfem::SparseMatrix> RE(mfem::Mult(*R, E));
  mfem::HypreParMatrix* P = h1_uncracked.Dof_TrueDof_Matrix();
  return std::unique_ptr<mfem::HypreParMatrix>(P->LeftDiagMult(*RE, h1_cracked.GetTrueDofOffsets()));
}

std::unique_ptr<mfem::HypreParMatrix> tied_gradient(mfem::ParFiniteElementSpace& h1_uncracked,
                                                    mfem::ParFiniteElementSpace& h1_cracked,
                                                    mfem::ParFiniteElementSpace& nd_cracked) {
  mfem::ParDiscreteLinearOperator g(&h1_cracked, &nd_cracked);
  g.AddDomainInterpolator(new mfem::GradientInterpolator);
  g.Assemble();
  g.Finalize();
  std::unique_ptr<mfem::HypreParMatrix> Gc(g.ParallelAssemble());
  std::unique_ptr<mfem::HypreParMatrix> E = h1_injection(h1_uncracked, h1_cracked);
  return std::unique_ptr<mfem::HypreParMatrix>(mfem::ParMult(Gc.get(), E.get(), true));
}

std::vector<int> cleaning_groups(const std::vector<int>& body_of_element, const std::vector<Pair>& pairs,
                                 int& ngroups) {
  int nbodies = 0;
  for (int b : body_of_element) nbodies = std::max(nbodies, b + 1);
  LowestRootSets sets(nbodies);
  const int ne = static_cast<int>(body_of_element.size());
  for (const Pair& p : pairs) {
    AXMP_REQUIRE(p.elem_plus >= 0 && p.elem_plus < ne && p.elem_minus >= 0 && p.elem_minus < ne,
                 "internal: a pair element outside the body array");
    const int a = body_of_element[p.elem_plus], b = body_of_element[p.elem_minus];
    if (a >= 0 && b >= 0 && a != b) sets.join(a, b);
  }
  std::vector<int> group(nbodies, -1), id(nbodies, -1);
  ngroups = 0;
  for (int b = 0; b < nbodies; ++b) {
    const int r = sets.find(b);  // the smallest body of b's group: groups numbered in that order
    if (id[r] < 0) id[r] = ngroups++;
    group[b] = id[r];
  }
  return group;
}

// ------------------------------------------------------------------ the definiteness guard

GuardStage1 guard_stage1(mfem::ParFiniteElementSpace& fes, const std::vector<LocalPair>& pairs,
                         const std::vector<double>& thickness) {
  mfem::ParMesh& pm = *fes.GetParMesh();
  // the faces on surfaces of each element (both sides of every pair)
  std::map<int, std::vector<std::pair<int, int>>> faces_of;  // element -> (boundary element, surface)
  for (const LocalPair& P : pairs) {
    AXMP_REQUIRE(P.surface >= 0 && P.surface < static_cast<int>(thickness.size()),
                 "internal: no thickness for a thin surface");
    faces_of[P.elem_plus].push_back({P.bdr_plus, P.surface});
    faces_of[P.elem_minus].push_back({P.bdr_minus, P.surface});
  }
  mfem::ConstantCoefficient one(1.0);
  mfem::CurlCurlIntegrator curlcurl(one);
  GuardStage1 g;
  mfem::Array<int> ev, bv;
  mfem::IsoparametricTransformation Tb;
  mfem::DenseMatrix K, Nk, cshape, Kc, Z, NZ, C;
  mfem::Vector gn;
  const int order = fes.GetMaxElementOrder();
  const mfem::IntegrationRule& irf = mfem::IntRules.Get(mfem::Geometry::TRIANGLE, 2 * order + 1);
  for (const auto& kv : faces_of) {
    const int e = kv.first;
    const mfem::FiniteElement& fe = *fes.GetFE(e);
    const int nd = fe.GetDof();
    mfem::ElementTransformation* T = pm.GetElementTransformation(e);
    curlcurl.AssembleElementMatrix(fe, *T, K);
    const mfem::IntegrationRule& irv = mfem::IntRules.Get(mfem::Geometry::TETRAHEDRON, std::max(1, T->OrderW()));
    double volume = 0;
    for (int q = 0; q < irv.GetNPoints(); ++q) {
      T->SetIntPoint(&irv.IntPoint(q));
      volume += irv.IntPoint(q).weight * T->Weight();
    }
    // N_K = sum_F (d/2) int_F (n . curl)(n . curl), the curls of the element's own shapes at the face's points
    Nk.SetSize(nd);
    Nk = 0.0;
    cshape.SetSize(nd, 3);
    gn.SetSize(nd);
    pm.GetElementVertices(e, ev);
    double h_perp_over_d = std::numeric_limits<double>::infinity();
    for (const auto& fs : kv.second) {
      const double d = thickness[fs.second];
      pm.GetBdrElementVertices(fs.first, bv);
      pm.GetBdrElementTransformation(fs.first, &Tb);
      double area = 0;
      for (int q = 0; q < irf.GetNPoints(); ++q) {
        const mfem::IntegrationPoint& ip = irf.IntPoint(q);
        Tb.SetIntPoint(&ip);
        double n[3];
        face_normal(Tb, n);
        const double w = ip.weight * Tb.Weight();
        area += w;
        const mfem::IntegrationPoint eip = face_to_element_point(ip, bv, ev);
        T->SetIntPoint(&eip);
        fe.CalcPhysCurlShape(*T, cshape);
        for (int i = 0; i < nd; ++i) gn(i) = cshape(i, 0) * n[0] + cshape(i, 1) * n[1] + cshape(i, 2) * n[2];
        mfem::AddMult_a_VVt(0.5 * d * w, gn, Nk);
      }
      h_perp_over_d = std::min(h_perp_over_d, 3 * volume / area / d);
    }
    // lambda_max(K^+ N) on the range of K (curl-free fields have no normal curl on the faces, so N vanishes on the
    // kernel of K): with K = V diag(l) V^T, the eigenvalues of Z^T N Z, Z = V_range diag(l_range)^-1/2
    Kc = K;
    mfem::DenseMatrixEigensystem eig(Kc);
    eig.Eval();
    const mfem::Vector& lam = eig.Eigenvalues();
    const mfem::DenseMatrix& V = eig.Eigenvectors();
    const double lmax = lam.Max();
    std::vector<int> range;
    for (int i = 0; i < nd; ++i)
      if (lam(i) > 1e-9 * lmax) range.push_back(i);
    const int r = static_cast<int>(range.size());
    Z.SetSize(nd, r);
    for (int j = 0; j < r; ++j)
      for (int i = 0; i < nd; ++i) Z(i, j) = V(i, range[j]) / std::sqrt(lam(range[j]));
    NZ.SetSize(nd, r);
    C.SetSize(r);
    mfem::Mult(Nk, Z, NZ);
    mfem::MultAtB(Z, NZ, C);
    C.Symmetrize();
    mfem::DenseMatrixEigensystem eig2(C);
    eig2.Eval();
    g.rho_max = std::max(g.rho_max, eig2.Eigenvalues().Max());
    g.min_h_perp_over_d = std::min(g.min_h_perp_over_d, h_perp_over_d);
    ++g.elements;
  }
  MPI_Allreduce(MPI_IN_PLACE, &g.rho_max, 1, MPI_DOUBLE, MPI_MAX, pm.GetComm());
  MPI_Allreduce(MPI_IN_PLACE, &g.min_h_perp_over_d, 1, MPI_DOUBLE, MPI_MIN, pm.GetComm());
  MPI_Allreduce(MPI_IN_PLACE, &g.elements, 1, MPI_LONG, MPI_SUM, pm.GetComm());
  return g;
}

GuardStage2 guard_stage2(mfem::HypreParMatrix& A_plus, mfem::HypreParMatrix& N, const mfem::Array<int>& ess_tdofs,
                         const std::function<void(const mfem::Vector&, mfem::Vector&)>& solve, double rtol,
                         int max_steps) {
  MPI_Comm comm = A_plus.GetComm();
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  auto dot = [&](const mfem::Vector& a, const mfem::Vector& b) {
    double s = a * b;
    sum_over_ranks(&s, 1, comm);
    return s;
  };
  // Lanczos for the pencil (N, A_plus) in the A_plus inner product, with full reorthogonalization: A_plus^-1 N is
  // self-adjoint in it, and the Ritz value of the tridiagonal T converges to lambda_max from below
  const int n = A_plus.Height();
  std::vector<mfem::Vector> V, AV;
  mfem::Vector v(n), Av(n), w(n), Nv(n), Aw(n);
  v.Randomize(1234 + rank);
  for (int i : ess_tdofs) v(i) = 0.0;
  A_plus.Mult(v, Av);
  GuardStage2 out;
  out.lambda_max = std::numeric_limits<double>::quiet_NaN();
  const double norm0 = std::sqrt(dot(v, Av));
  if (!(std::isfinite(norm0) && norm0 > 0)) return out;  // A_plus not positive on a random vector: no value
  v /= norm0;
  Av /= norm0;
  std::vector<double> alpha, beta;
  double scale = 0;
  for (int j = 0; j < max_steps; ++j) {
    V.push_back(v);
    AV.push_back(Av);
    N.Mult(v, Nv);
    for (int i : ess_tdofs) Nv(i) = 0.0;
    solve(Nv, w);
    for (int i : ess_tdofs) w(i) = 0.0;
    alpha.push_back(dot(v, Nv));  // (v, A^-1 N v)_A
    for (int pass = 0; pass < 2; ++pass)
      for (size_t i = 0; i < V.size(); ++i) w.Add(-dot(AV[i], w), V[i]);
    A_plus.Mult(w, Aw);
    const double wAw = dot(w, Aw);
    // a failed solve (or a non-finite operator) gives no eigenvalue: stop before the tridiagonal sees it. The dots
    // are reduced, so every rank stops here together.
    if (!std::isfinite(alpha.back()) || !std::isfinite(wAw)) {
      out.lambda_max = out.residual = std::numeric_limits<double>::quiet_NaN();
      out.steps = static_cast<int>(alpha.size());
      out.converged = false;
      return out;
    }
    const double b = std::sqrt(std::max(wAw, 0.0));
    beta.push_back(b);
    scale = std::max({scale, std::fabs(alpha.back()), b});
    const int m = static_cast<int>(alpha.size());
    mfem::DenseMatrix T(m);
    T = 0.0;
    for (int i = 0; i < m; ++i) {
      T(i, i) = alpha[i];
      if (i + 1 < m) T(i, i + 1) = T(i + 1, i) = beta[i];
    }
    mfem::DenseMatrixEigensystem eig(T);
    eig.Eval();
    const mfem::Vector& lam = eig.Eigenvalues();
    int imax = 0;
    for (int i = 1; i < m; ++i)
      if (lam(i) > lam(imax)) imax = i;
    // rank 0's eigenvalues for every rank: T is the same everywhere, but LAPACK on ranks with different kernels may
    // differ in the last bits, and the stop below must be taken by all ranks or none
    double ritz[2] = {lam(imax), std::fabs(b * eig.Eigenvectors()(m - 1, imax))};
    MPI_Bcast(ritz, 2, MPI_DOUBLE, 0, comm);
    out.lambda_max = ritz[0];
    out.residual = ritz[1];
    out.steps = m;
    // converged, or an invariant subspace (the Krylov space is exhausted); otherwise, after max_steps, the Ritz value
    // is only a lower bound of lambda_max and `converged` stays false
    if (out.residual < rtol * std::fabs(out.lambda_max) || b <= 1e-14 * scale) {
      out.converged = std::isfinite(out.lambda_max);
      break;
    }
    v = w;
    v /= b;
    Av = Aw;
    Av /= b;
  }
  return out;
}

GuardDecision guard_decide(double rho_max, const std::function<GuardStage2()>& stage2) {
  GuardDecision d;
  d.rho_max = rho_max;
  if (rho_max < 1.0) return d;  // every element is definite on its own: the operator is
  d.stage2_ran = true;
  const GuardStage2 s = stage2();
  d.lambda = s.lambda_max;
  // fail closed: a value that is not finite, or the lower bound of an unconverged Lanczos run (lambda_max may lie
  // above 0.95 whatever the bound), cannot accept the operator
  d.stage2_failed = !s.converged || !std::isfinite(s.lambda_max);
  d.verdict = d.stage2_failed || d.lambda >= 0.95 ? GuardVerdict::refuse
              : d.lambda > 0.5                     ? GuardVerdict::warn
                                                   : GuardVerdict::pass;
  return d;
}

GuardDecision guard_decide(double rho_max, const std::function<double()>& stage2) {
  return guard_decide(rho_max, std::function<GuardStage2()>([&stage2]() {
                        GuardStage2 s;
                        s.lambda_max = stage2();
                        s.converged = true;  // a bare value is taken as converged; a non-finite one is still refused
                        return s;
                      }));
}

// ------------------------------------------------------------------ the solver

std::vector<double> sheet_gauge_factors(mfem::ParMesh& pm, const std::vector<LocalPair>& pairs,
                                        const std::vector<double>& permeance, const std::vector<double>& h_e,
                                        const std::vector<double>& nu_e) {
  const int ne = pm.GetNE();
  AXMP_REQUIRE(static_cast<int>(h_e.size()) == ne && static_cast<int>(nu_e.size()) == ne,
               "internal: the gauge factors need h and nu of every local element");
  std::vector<double> pmin(ne, -1), factor(ne, 1.0);
  for (const LocalPair& p : pairs) {
    AXMP_REQUIRE(p.surface >= 0 && p.surface < static_cast<int>(permeance.size()) && permeance[p.surface] > 0,
                 "internal: a thin surface without a positive permeance");
    for (int e : {p.elem_plus, p.elem_minus})
      pmin[e] = pmin[e] < 0 ? permeance[p.surface] : std::min(pmin[e], permeance[p.surface]);
  }
  for (int e = 0; e < ne; ++e)
    if (pmin[e] > 0) factor[e] = 1.0 + h_e[e] / (nu_e[e] * pmin[e]);
  return factor;
}

std::vector<int> jump_space_dofs(mfem::ParFiniteElementSpace& h1, const std::vector<LocalPair>& pairs) {
  // the markers are summed over the ranks that share an unknown (Synchronize: bitwise OR), so that its owner sees them
  mfem::Array<int> on_plus(h1.GetVSize()), on_minus(h1.GetVSize()), dofs;
  on_plus = 0;
  on_minus = 0;
  for (const LocalPair& p : pairs) {
    h1.GetBdrElementDofs(p.bdr_plus, dofs);
    for (int q : dofs) on_plus[q] = 1;
    h1.GetBdrElementDofs(p.bdr_minus, dofs);
    for (int q : dofs) on_minus[q] = 1;
  }
  h1.Synchronize(on_plus);
  h1.Synchronize(on_minus);
  std::vector<int> selected;
  for (int q = 0; q < h1.GetVSize(); ++q) {
    const int t = h1.GetLocalTDofNumber(q);
    if (t >= 0 && on_plus[q] && !on_minus[q]) selected.push_back(t);
  }
  std::sort(selected.begin(), selected.end());
  selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
  return selected;
}

namespace {

// The symmetric multiplicative correction: y = J x; y += B (x - A y); y += J (x - A y), with B the base preconditioner
// and J = G_j (G_j^T A G_j)^-1 G_j^T, the inverse applied as one BoomerAMG V-cycle. Symmetric when J and B are.
class JumpCorrection : public mfem::Solver {
 public:
  JumpCorrection(mfem::HypreParMatrix& A, mfem::Solver& base, mfem::ParFiniteElementSpace& h1,
                 mfem::HypreParMatrix& G, const std::vector<LocalPair>& pairs, const mfem::Array<int>& ess)
      : mfem::Solver(A.Height(), A.Width()), A_(A), base_(base) {
    ess.Copy(ess_);
    // the H1 unknowns on "+" faces and not on "-" ones: the "+" copies of the split vertices, edges and faces
    const std::vector<int> selected = jump_space_dofs(h1, pairs);
    HYPRE_BigInt nlocal = static_cast<HYPRE_BigInt>(selected.size()), offset = 0, total = 0;
    MPI_Scan(&nlocal, &offset, 1, HYPRE_MPI_BIG_INT, MPI_SUM, h1.GetComm());
    offset -= nlocal;
    MPI_Allreduce(&nlocal, &total, 1, HYPRE_MPI_BIG_INT, MPI_SUM, h1.GetComm());
    if (total == 0) return;  // no split unknown anywhere: the base preconditioner alone
    // S: the selected true H1 unknowns (a block-diagonal selection, local rows to local columns)
    col_starts_[0] = offset;
    col_starts_[1] = offset + nlocal;
    row_starts_[0] = h1.GetTrueDofOffsets()[0];
    row_starts_[1] = h1.GetTrueDofOffsets()[1];
    S_local_ = std::make_unique<mfem::SparseMatrix>(h1.GetTrueVSize(), static_cast<int>(nlocal));
    for (int k = 0; k < static_cast<int>(nlocal); ++k) S_local_->Set(selected[k], k, 1.0);
    S_local_->Finalize();
    S_ = std::make_unique<mfem::HypreParMatrix>(h1.GetComm(), h1.GlobalTrueVSize(), total, row_starts_, col_starts_,
                                                S_local_.get());
    Gj_.reset(mfem::ParMult(&G, S_.get()));
    Gj_->EliminateRows(ess_);  // the jump space vanishes on the essential unknowns, as A's free block sees it
    Aj_.reset(mfem::RAP(&A, Gj_.get()));
    amg_ = std::make_unique<mfem::HypreBoomerAMG>(*Aj_);
    amg_->SetPrintLevel(0);
    // G_j^T A G_j is singular up to the gauge mass for a closed surface (the constant jump): hypre's setup may report
    // it, and the V-cycle is still a useful correction
    amg_->SetErrorMode(mfem::HypreSolver::IGNORE_HYPRE_ERRORS);
    mfem::Vector z(Aj_->Height()), y(Aj_->Height());
    z = 0.0;
    amg_->Mult(z, y);  // the setup, here rather than in the first iteration
  }
  void SetOperator(const mfem::Operator&) override {}
  void Mult(const mfem::Vector& x, mfem::Vector& y) const override {
    if (!amg_) {
      base_.Mult(x, y);
      return;
    }
    correct(x, y);
    r_.SetSize(x.Size());
    t_.SetSize(x.Size());
    A_.Mult(y, r_);
    r_.Neg();
    r_ += x;
    base_.Mult(r_, t_);
    y += t_;
    A_.Mult(y, r_);
    r_.Neg();
    r_ += x;
    correct(r_, t_);
    y += t_;
  }

 private:
  // t = G_j AMG(G_j^T x), zero on the essential unknowns
  void correct(const mfem::Vector& x, mfem::Vector& t) const {
    xf_ = x;
    for (int i : ess_) xf_(i) = 0.0;
    c_.SetSize(Gj_->Width());
    e_.SetSize(Gj_->Width());
    t.SetSize(Gj_->Height());
    Gj_->MultTranspose(xf_, c_);
    e_ = 0.0;
    amg_->Mult(c_, e_);
    Gj_->Mult(e_, t);
    for (int i : ess_) t(i) = 0.0;
  }
  mfem::HypreParMatrix& A_;
  mfem::Solver& base_;
  mfem::Array<int> ess_;
  HYPRE_BigInt row_starts_[2] = {0, 0}, col_starts_[2] = {0, 0};
  std::unique_ptr<mfem::SparseMatrix> S_local_;
  std::unique_ptr<mfem::HypreParMatrix> S_, Gj_, Aj_;
  std::unique_ptr<mfem::HypreBoomerAMG> amg_;
  mutable mfem::Vector xf_, c_, e_, t_, r_;
};

}  // namespace

std::unique_ptr<mfem::Solver> jump_preconditioner(mfem::HypreParMatrix& A, mfem::Solver& base,
                                                  mfem::ParFiniteElementSpace& h1_cracked,
                                                  mfem::HypreParMatrix& G_cracked, const std::vector<LocalPair>& pairs,
                                                  const mfem::Array<int>& ess_tdofs) {
  return std::make_unique<JumpCorrection>(A, base, h1_cracked, G_cracked, pairs, ess_tdofs);
}

}  // namespace surface3d
}  // namespace axmp
