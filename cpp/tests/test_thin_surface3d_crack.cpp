// The crack of the serial 3D mesh along thin surfaces (one rank): combinatorics, numbering, attributes, the rules for
// rims, junctions, holes, closed shells, a torus, superconductors and other interior groups, the refusal of an
// under-resolved surface (a strip one cell wide, a strip touching a plate at a vertex, a surface of one triangle),
// refinement and curved nodes; and the cleaning groups.
//
// Independent references: the expected number of copies of every vertex follows from the lattice geometry of each case
// (2 inside a sheet, 3 inside a junction line of three half-sheets, 1 on a rim or off the surfaces, 1 where a
// superconductor holds both sides), the expected pair counts from the lattice squares (two triangles each). Everything
// here is exact integer or bitwise arithmetic.
#include <map>

#include <nlohmann/json.hpp>

#include "axionmultiphysics/core.hpp"
#include "thin_surface3d_test_util.hpp"

using namespace ts3t;

#if defined(MFEM_USE_MPI)
namespace s3 = axmp::surface3d;

namespace {

int max_attr(mfem::Mesh& m) {
  int a = 0;
  for (int e = 0; e < m.GetNE(); ++e) a = std::max(a, m.GetAttribute(e));
  for (int b = 0; b < m.GetNBE(); ++b) a = std::max(a, m.GetBdrAttribute(b));
  return a;
}

// The rectangle of `groups` that holds an input face (by its lattice vertices), and the group's index; -1 if none.
int group_of_face(const BoxSpec& spec, const Box& box, const int v[3], const Rect** rect) {
  double cen[3] = {0, 0, 0};
  for (int a = 0; a < 3; ++a)
    for (int c = 0; c < 3; ++c) cen[c] += lat_of(box, v[a])[c] / 3.0;
  for (size_t g = 0; g < spec.groups.size(); ++g)
    for (const Rect& r : spec.groups[g].rects)
      if (in_rect(r, lat_of(box, v[0])) && in_rect(r, lat_of(box, v[1])) && in_rect(r, lat_of(box, v[2])) &&
          !in_hole(r, cen) && !is_dropped(r, lat_of(box, v[0]), lat_of(box, v[1]), lat_of(box, v[2]))) {
        *rect = &r;
        return static_cast<int>(g);
      }
  return -1;
}

// Generic checks of a crack of box.mesh with the surfaces groups[0 .. nsurf-1] of spec, and the expected number of
// copies of each input vertex (by its lattice point). Returns the crack.
s3::Crack check_crack(const char* name, const BoxSpec& spec, Box& box, int nsurf,
                      const std::function<int(const int*)>& copies, long uncracked_expected = 0,
                      const std::vector<int>& uncut = {}) {
  mfem::Mesh& m = *box.mesh;
  s3::CrackOptions opt;
  for (int k = 0; k < nsurf; ++k) opt.surface_attrs.push_back(spec.groups[k].attr);
  opt.uncut_element_attrs = uncut;
  const int nv0 = m.GetNV(), ne0 = m.GetNE(), nbe0 = m.GetNBE();
  s3::Crack c = s3::crack_mesh(m, opt);
  check(m.GetNV() == nv0 && m.GetNE() == ne0 && m.GetNBE() == nbe0, "%s: the input mesh was modified", name);
  if (!c.mesh) {
    check(false, "%s: no cracked mesh", name);
    return c;
  }
  mfem::Mesh& M = *c.mesh;
  // elements: same count, order, attribute and vertex order (through vertex_origin)
  check(M.GetNE() == ne0, "%s: %d elements after the crack, %d before", name, M.GetNE(), ne0);
  check(static_cast<int>(c.vertex_origin.size()) == M.GetNV(), "%s: vertex_origin has %zu entries for %d vertices",
        name, c.vertex_origin.size(), M.GetNV());
  bool sorted = true;
  for (size_t i = 1; i < c.vertex_origin.size(); ++i) sorted = sorted && c.vertex_origin[i] >= c.vertex_origin[i - 1];
  check(sorted, "%s: vertex_origin is not non-decreasing (copies must be numbered right after their vertex)", name);
  std::vector<int> ncopies(nv0, 0);
  for (int o : c.vertex_origin) {
    if (o < 0 || o >= nv0) {
      check(false, "%s: vertex_origin entry %d outside [0, %d)", name, o, nv0);
      return c;
    }
    ++ncopies[o];
  }
  long bad_copies = 0, bad_coord = 0;
  int first_bad = -1;
  for (int v = 0; v < nv0; ++v) {
    const int want = copies(lat_of(box, v));
    if (ncopies[v] != want) {
      if (first_bad < 0) first_bad = v;
      ++bad_copies;
    }
  }
  check(bad_copies == 0, "%s: %ld vertices with the wrong number of copies (first: lattice (%d, %d, %d) has %d, "
        "expected %d)", name, bad_copies, first_bad < 0 ? 0 : lat_of(box, first_bad)[0],
        first_bad < 0 ? 0 : lat_of(box, first_bad)[1], first_bad < 0 ? 0 : lat_of(box, first_bad)[2],
        first_bad < 0 ? 0 : ncopies[first_bad], first_bad < 0 ? 0 : copies(lat_of(box, first_bad)));
  for (int v = 0; v < M.GetNV(); ++v) {
    const double* a = M.GetVertex(v);
    const double* b = m.GetVertex(c.vertex_origin[v]);
    if (a[0] != b[0] || a[1] != b[1] || a[2] != b[2]) ++bad_coord;
  }
  check(bad_coord == 0, "%s: %ld copies are not at their vertex's coordinates", name, bad_coord);
  long bad_el = 0;
  for (int e = 0; e < ne0; ++e) {
    mfem::Array<int> a, b;
    m.GetElementVertices(e, a);
    M.GetElementVertices(e, b);
    bool same = a.Size() == b.Size() && M.GetAttribute(e) == m.GetAttribute(e);
    for (int i = 0; same && i < a.Size(); ++i) same = c.vertex_origin[b[i]] == a[i];
    if (!same) ++bad_el;
  }
  check(bad_el == 0, "%s: %ld elements changed attribute or vertex order", name, bad_el);
  // attributes of the "-" copies
  const int amax = max_attr(m);
  check(static_cast<int>(c.minus_attrs.size()) == nsurf, "%s: %zu minus attributes for %d surfaces", name,
        c.minus_attrs.size(), nsurf);
  std::set<int> ma(c.minus_attrs.begin(), c.minus_attrs.end());
  check(static_cast<int>(ma.size()) == nsurf, "%s: the minus attributes are not distinct", name);
  for (int a : c.minus_attrs)
    check(a > amax && a != 898 && a != 901, "%s: minus attribute %d is not above every attribute in use (%d)", name, a,
          amax);
  // pairs
  long tagged = 0;
  for (int k = 0; k < nsurf; ++k) tagged += box.tagged[k];
  check(static_cast<long>(c.pairs.size()) + c.uncracked_faces == tagged,
        "%s: %zu pairs + %ld uncracked faces for %ld tagged faces", name, c.pairs.size(), c.uncracked_faces, tagged);
  check(c.uncracked_faces == uncracked_expected, "%s: %ld uncracked faces, expected %ld", name, c.uncracked_faces,
        uncracked_expected);
  check(M.GetNBE() == nbe0 + static_cast<int>(c.pairs.size()), "%s: %d boundary elements, expected %d + %zu", name,
        M.GetNBE(), nbe0, c.pairs.size());
  long bad_pair = 0, bad_side = 0, bad_attr = 0, bad_perm = 0, not_bdr = 0;
  std::set<std::array<int, 3>> pair_faces;
  for (const s3::Pair& p : c.pairs) {
    if (p.bdr_plus < 0 || p.bdr_plus >= M.GetNBE() || p.bdr_minus < 0 || p.bdr_minus >= M.GetNBE() ||
        p.surface < 0 || p.surface >= nsurf) {
      ++bad_pair;
      continue;
    }
    int e, info;
    M.GetBdrElementAdjacentElement(p.bdr_plus, e, info);
    if (e != p.elem_plus) ++bad_pair;
    M.GetBdrElementAdjacentElement(p.bdr_minus, e, info);
    if (e != p.elem_minus) ++bad_pair;
    for (int b : {p.bdr_plus, p.bdr_minus}) {
      int e1, e2;
      M.GetFaceElements(M.GetBdrElementFaceIndex(b), &e1, &e2);
      if (e2 >= 0) ++not_bdr;
    }
    if (M.GetBdrAttribute(p.bdr_plus) != spec.groups[p.surface].attr ||
        M.GetBdrAttribute(p.bdr_minus) != c.minus_attrs[p.surface])
      ++bad_attr;
    mfem::Array<int> vp, vm;
    M.GetBdrElementVertices(p.bdr_plus, vp);
    M.GetBdrElementVertices(p.bdr_minus, vm);
    int ov[3];
    for (int i = 0; i < 3; ++i) {
      const int j = p.perm[i];
      if (j < 0 || j > 2 || c.vertex_origin[vp[i]] != c.vertex_origin[vm[j]]) ++bad_perm;
      ov[i] = c.vertex_origin[vp[i]];
    }
    std::array<int, 3> key = {ov[0], ov[1], ov[2]};
    std::sort(key.begin(), key.end());
    pair_faces.insert(key);
    const Rect* r = nullptr;
    const int g = group_of_face(spec, box, ov, &r);
    if (g != p.surface || !r) {
      ++bad_pair;
      continue;
    }
    // "+" is the side the input face's normal points to: the centroid of elem_plus lies on that side
    mfem::Array<int> ev;
    double cp = 0, cm = 0;
    M.GetElementVertices(p.elem_plus, ev);
    for (int i = 0; i < 4; ++i) cp += lat_of(box, c.vertex_origin[ev[i]])[r->axis] / 4.0;
    M.GetElementVertices(p.elem_minus, ev);
    for (int i = 0; i < 4; ++i) cm += lat_of(box, c.vertex_origin[ev[i]])[r->axis] / 4.0;
    if ((cp - r->c) * r->sign <= 0 || (cm - r->c) * r->sign >= 0) ++bad_side;
  }
  check(bad_pair == 0, "%s: %ld pairs with wrong elements, indices or surface", name, bad_pair);
  check(not_bdr == 0, "%s: %ld faces of pairs still have two elements", name, not_bdr);
  check(bad_attr == 0, "%s: %ld pairs with wrong boundary attributes", name, bad_attr);
  check(bad_perm == 0, "%s: %ld wrong pair vertex correspondences", name, bad_perm);
  check(bad_side == 0, "%s: %ld pairs with \"+\" on the wrong side", name, bad_side);
  check(static_cast<long>(pair_faces.size()) == static_cast<long>(c.pairs.size()), "%s: a face is paired twice", name);
  // the other boundary elements keep their attribute and their elements
  std::map<std::array<int, 3>, std::pair<int, int>> in_elems;
  std::map<int, long> in_count, out_count;
  std::set<int> surf(opt.surface_attrs.begin(), opt.surface_attrs.end());
  for (int b = 0; b < nbe0; ++b) {
    if (surf.count(m.GetBdrAttribute(b))) continue;
    ++in_count[m.GetBdrAttribute(b)];
    mfem::Array<int> v;
    m.GetBdrElementVertices(b, v);
    std::array<int, 3> key = {v[0], v[1], v[2]};
    std::sort(key.begin(), key.end());
    int e1, e2;
    m.GetFaceElements(m.GetBdrElementFaceIndex(b), &e1, &e2);
    in_elems[key] = {std::min(e1, e2), std::max(e1, e2)};
  }
  long bad_other = 0;
  for (int b = 0; b < M.GetNBE(); ++b) {
    const int a = M.GetBdrAttribute(b);
    if (surf.count(a) || ma.count(a)) continue;
    ++out_count[a];
    mfem::Array<int> v;
    M.GetBdrElementVertices(b, v);
    std::array<int, 3> key = {c.vertex_origin[v[0]], c.vertex_origin[v[1]], c.vertex_origin[v[2]]};
    std::sort(key.begin(), key.end());
    int e1, e2;
    M.GetFaceElements(M.GetBdrElementFaceIndex(b), &e1, &e2);
    auto it = in_elems.find(key);
    if (it == in_elems.end() || it->second != std::make_pair(std::min(e1, e2), std::max(e1, e2))) ++bad_other;
  }
  check(in_count == out_count, "%s: the other boundary groups changed size", name);
  check(bad_other == 0, "%s: %ld other boundary elements lost their face or its elements", name, bad_other);
  note("  %s: %d -> %d vertices, %zu pairs, %ld uncracked faces", name, nv0, M.GetNV(), c.pairs.size(),
       c.uncracked_faces);
  return c;
}

bool inside(int v, int lo, int hi) { return v > lo && v < hi; }

void plate_and_shells() {
  const int n = 8;
  {  // an open plate: rims single, interior doubled
    BoxSpec s;
    s.n = n;
    s.seed = 11;
    s.jitter = 0.2;
    s.groups = {{10, {plate_x(n, 4, 2, 6)}}};
    Box b = make_box(s);
    check_crack("plate", s, b, 1, [](const int* p) {
      return p[0] == 4 && inside(p[1], 2, 6) && inside(p[2], 2, 6) ? 2 : 1;
    });
    check(b.tagged[0] == 30, "plate: %ld faces tagged, expected 30", b.tagged[0]);
  }
  {  // the same plate with "+" on the -x side
    BoxSpec s;
    s.n = n;
    s.seed = 12;
    s.jitter = 0.2;
    s.groups = {{10, {plate_x(n, 4, 2, 6, -1)}}};
    Box b = make_box(s);
    check_crack("plate, + on -x", s, b, 1, [](const int* p) {
      return p[0] == 4 && inside(p[1], 2, 6) && inside(p[2], 2, 6) ? 2 : 1;
    });
  }
  {  // a closed shell: every vertex on it doubled
    BoxSpec s;
    s.n = n;
    s.seed = 13;
    s.jitter = 0.2;
    s.groups = {{12, box_shell(2, 6)}};
    Box b = make_box(s);
    auto on = [](const int* p) {
      const bool in = p[0] >= 2 && p[0] <= 6 && p[1] >= 2 && p[1] <= 6 && p[2] >= 2 && p[2] <= 6;
      const bool face = p[0] == 2 || p[0] == 6 || p[1] == 2 || p[1] == 6 || p[2] == 2 || p[2] == 6;
      return in && face;
    };
    check_crack("closed shell", s, b, 1, [&](const int* p) { return on(p) ? 2 : 1; });
    check(b.tagged[0] == 6 * 32, "closed shell: %ld faces tagged", b.tagged[0]);
  }
  {  // an open tube: the two end rims single
    BoxSpec s;
    s.n = n;
    s.seed = 14;
    s.jitter = 0.2;
    s.groups = {{13, tube_z(2, 6, 1, 7)}};
    Box b = make_box(s);
    check_crack("open tube", s, b, 1, [](const int* p) {
      const bool side = (p[0] == 2 || p[0] == 6) ? (p[1] >= 2 && p[1] <= 6)
                                                 : ((p[1] == 2 || p[1] == 6) && p[0] >= 2 && p[0] <= 6);
      return side && inside(p[2], 1, 7) ? 2 : 1;
    });
  }
  {  // a junction of three half-sheets: two surfaces, the junction line tripled
    BoxSpec s;
    s.n = n;
    s.seed = 15;
    s.jitter = 0.2;
    Rect bb;  // y = 4, z in [2, 6] (first range: axis z), x in [4, 6] (second range: axis x)
    bb.axis = 1;
    bb.c = 4;
    bb.lo[0] = 2;
    bb.hi[0] = 6;
    bb.lo[1] = 4;
    bb.hi[1] = 6;
    bb.drop_corner[1] = true;  // (z = 2, x = 6): a rim-only corner; (z = 6, x = 4) is on the junction line
    s.groups = {{10, {plate_x(n, 4, 2, 6)}}, {11, {bb}}};
    Box b = make_box(s);
    check_crack("T junction", s, b, 2, [](const int* p) {
      const bool a = p[0] == 4 && inside(p[1], 2, 6) && inside(p[2], 2, 6);
      const bool bsheet = p[1] == 4 && p[0] >= 4 && p[0] < 6 && inside(p[2], 2, 6);
      if (a && bsheet) return 3;  // the junction line x = 4, y = 4
      return (a || bsheet) ? 2 : 1;
    });
  }
  {  // a plate with a hole: both rims single
    BoxSpec s;
    s.n = n;
    s.seed = 16;
    s.jitter = 0.2;
    Rect r = plate_x(n, 4, 1, 7);
    r.hole_lo[0] = r.hole_lo[1] = 3;
    r.hole_hi[0] = r.hole_hi[1] = 5;
    s.groups = {{10, {r}}};
    Box b = make_box(s);
    check_crack("plate with a hole", s, b, 1, [](const int* p) {
      const bool sheet = p[0] == 4 && inside(p[1], 1, 7) && inside(p[2], 1, 7);
      const bool hole = p[1] >= 3 && p[1] <= 5 && p[2] >= 3 && p[2] <= 5;
      return sheet && !hole ? 2 : 1;
    });
    check(b.tagged[0] == 2 * (36 - 4) - 2, "plate with a hole: %ld faces tagged", b.tagged[0]);
  }
  {  // a closed torus shell
    BoxSpec s;
    s.n = n;
    s.seed = 17;
    s.jitter = 0.2;
    s.groups = {{14, torus_shell(1, 7, 3, 5, 2, 6)}};
    Box b = make_box(s);
    auto on = [](const int* p) {
      const bool slab = p[2] >= 2 && p[2] <= 6;
      const bool outer = (p[0] == 1 || p[0] == 7) ? (p[1] >= 1 && p[1] <= 7)
                                                  : ((p[1] == 1 || p[1] == 7) && p[0] >= 1 && p[0] <= 7);
      const bool inner = (p[0] == 3 || p[0] == 5) ? (p[1] >= 3 && p[1] <= 5)
                                                  : ((p[1] == 3 || p[1] == 5) && p[0] >= 3 && p[0] <= 5);
      const bool ring = p[0] >= 1 && p[0] <= 7 && p[1] >= 1 && p[1] <= 7 &&
                        !(p[0] > 3 && p[0] < 5 && p[1] > 3 && p[1] < 5);
      const bool cap = (p[2] == 2 || p[2] == 6) && ring;
      return (slab && (outer || inner)) || cap;
    };
    check_crack("torus shell", s, b, 1, [&](const int* p) { return on(p) ? 2 : 1; });
  }
}

void superconductors() {
  const int n = 8;
  {  // a superconducting block astride the plate: its faces stay whole, the block stays one body
    BoxSpec s;
    s.n = n;
    s.seed = 21;
    s.jitter = 0.2;
    s.groups = {{10, {plate_x(n, 4, 1, 7)}}};  // two cells between the rim and the block on every side
    s.elem_attr = [](const double* c) {
      return (c[0] > 3 && c[0] < 5 && c[1] > 3 && c[1] < 5 && c[2] > 3 && c[2] < 5) ? 3 : 1;
    };
    Box b = make_box(s);
    check_crack("superconductor astride the plate", s, b, 1, [](const int* p) {
      const bool sheet = p[0] == 4 && inside(p[1], 1, 7) && inside(p[2], 1, 7);
      const bool held = p[1] >= 3 && p[1] <= 5 && p[2] >= 3 && p[2] <= 5;
      return sheet && !held ? 2 : 1;
    }, 8, {3});
  }
  {  // two different superconductors on the two sides: cracked
    BoxSpec s;
    s.n = n;
    s.seed = 22;
    s.jitter = 0.2;
    s.groups = {{10, {plate_x(n, 4, 2, 6)}}};
    s.elem_attr = [](const double* c) {
      if (c[1] > 3 && c[1] < 5 && c[2] > 3 && c[2] < 5) {
        if (c[0] > 3 && c[0] < 4) return 3;
        if (c[0] > 4 && c[0] < 5) return 4;
      }
      return 1;
    };
    Box b = make_box(s);
    check_crack("two superconductors across the plate", s, b, 1, [](const int* p) {
      return p[0] == 4 && inside(p[1], 2, 6) && inside(p[2], 2, 6) ? 2 : 1;
    }, 0, {3, 4});
  }
}

void other_groups() {
  const int n = 8;
  BoxSpec s;
  s.n = n;
  s.seed = 31;
  s.jitter = 0.2;
  Rect z;  // an interior group across the plate: z = 4, x and y in [0, 8]
  z.axis = 2;
  z.c = 4;
  z.lo[0] = z.lo[1] = 0;
  z.hi[0] = z.hi[1] = 8;
  s.groups = {{10, {plate_x(n, 4, 2, 6)}}, {7, {z}}};
  Box b = make_box(s);
  check_crack("plate and another interior group", s, b, 1, [](const int* p) {
    return p[0] == 4 && inside(p[1], 2, 6) && inside(p[2], 2, 6) ? 2 : 1;
  });
}

// Expects crack_mesh to refuse `s` as under-resolved with `edges` unseparated edges, one of them with its midpoint in
// the lattice box [lo, hi] (lattice units).
void expect_underresolved(const char* name, const BoxSpec& s, const std::vector<int>& attrs, int edges,
                          const double lo[3], const double hi[3]) {
  Box b = make_box(s);
  s3::CrackOptions opt;
  opt.surface_attrs = attrs;
  bool thrown = false;
  try {
    (void)s3::crack_mesh(*b.mesh, opt);
  } catch (const axmp::Error& e) {
    thrown = true;
    check(e.code() == s3::kUnderresolved, "%s: code '%s', expected '%s'", name, e.code().c_str(), s3::kUnderresolved);
    try {
      const nlohmann::json d = nlohmann::json::parse(e.details());
      check(d.value("edges", 0) == edges, "%s: details.edges = %d, expected %d", name, d.value("edges", 0), edges);
      const auto loc = d.at("location");
      bool in = loc.size() == 3;
      for (int k = 0; in && k < 3; ++k) {
        const double x = loc[k].get<double>() * s.n;
        in = x >= lo[k] - 1e-9 && x <= hi[k] + 1e-9;
      }
      check(in, "%s: details.location %s is not on the unseparated triangle", name, loc.dump().c_str());
    } catch (const std::exception& x) {
      check(false, "%s: details are not the JSON object of the interface: %s ('%s')", name, x.what(),
            e.details().c_str());
    }
  } catch (const std::exception& x) {
    thrown = true;
    check(false, "%s: not an axmp::Error: %s", name, x.what());
  }
  check(thrown, "%s: an under-resolved surface was accepted", name);
}

void refusals() {
  const int n = 8;
  {  // Surfaces touching at a vertex. A strip one cell wide on z = 4 (x in [4, 5], y in [4, 6]) has its side x = 4 on
     // the plate x = 4. Its corner (4, 4, 4) is inside the plate, so it has two copies (the plate's sides), but the
     // strip's two sides meet around its free rim there: its corner triangle (4,4)-(5,4)-(5,5) and the interior edge
     // (4,4)-(5,5) keep one copy of every vertex on both sides. Refused (three edges); a rule that refuses only edges
     // whose two vertices are single accepts it.
    BoxSpec s;
    s.n = n;
    s.seed = 43;
    Rect strip;
    strip.axis = 2;
    strip.c = 4;
    strip.lo[0] = 4;
    strip.hi[0] = 5;  // x
    strip.lo[1] = 4;
    strip.hi[1] = 6;  // y
    s.groups = {{10, {plate_x(n, 4, 1, 7)}}, {11, {strip}}};
    const double lo[3] = {4, 4, 4}, hi[3] = {5, 5, 4};
    expect_underresolved("strip touching a plate", s, {10, 11}, 3, lo, hi);
  }
  {  // A surface of one triangle, (y, z) = (3, 3), (3, 4), (4, 4) on x = 4: its three vertices are on its rim and its
     // edges belong to it alone, so its two sides stay one face of the mesh. Refused (three edges).
    BoxSpec s;
    s.n = n;
    s.seed = 44;
    Rect r = plate_x(n, 4, 3, 4);
    r.drop_corner[1] = false;
    s.groups = {{10, {r}}};
    const double lo[3] = {4, 3, 3}, hi[3] = {4, 4, 4};
    expect_underresolved("one triangle", s, {10}, 3, lo, hi);
  }
  {  // a strip one cell wide: every vertex is on the rim, the interior edges cannot be split
    BoxSpec s;
    s.n = n;
    s.seed = 41;
    Rect r = plate_x(n, 4, 0, 0);
    r.lo[0] = 4;
    r.hi[0] = 5;  // y in [4, 5]
    r.lo[1] = 2;
    r.hi[1] = 6;  // z in [2, 6]
    s.groups = {{10, {r}}};
    Box b = make_box(s);
    s3::CrackOptions opt;
    opt.surface_attrs = {10};
    bool thrown = false;
    try {
      (void)s3::crack_mesh(*b.mesh, opt);
    } catch (const axmp::Error& e) {
      thrown = true;
      check(e.code() == s3::kUnderresolved, "strip: code '%s', expected '%s'", e.code().c_str(), s3::kUnderresolved);
      try {
        const nlohmann::json d = nlohmann::json::parse(e.details());
        check(d.value("edges", 0) > 0, "strip: details.edges = %d", d.value("edges", 0));
        const auto loc = d.at("location");
        check(loc.size() == 3 && std::fabs(loc[0].get<double>() - 0.5) < 1e-12 && loc[1].get<double>() >= 0.5 - 1e-12 &&
                  loc[1].get<double>() <= 0.625 + 1e-12 && loc[2].get<double>() >= 0.25 - 1e-12 &&
                  loc[2].get<double>() <= 0.75 + 1e-12,
              "strip: details.location is not on the strip: %s", loc.dump().c_str());
      } catch (const std::exception& x) {
        check(false, "strip: details are not the JSON object of the interface: %s ('%s')", x.what(),
              e.details().c_str());
      }
    } catch (const std::exception& x) {
      thrown = true;
      check(false, "strip: not an axmp::Error: %s", x.what());
    }
    check(thrown, "strip: an under-resolved surface was accepted");
  }
  {  // a tagged face on the outer boundary
    BoxSpec s;
    s.n = n;
    s.seed = 42;
    s.groups = {{10, {plate_x(n, 0, 2, 6)}}};
    Box b = make_box(s);
    s3::CrackOptions opt;
    opt.surface_attrs = {10};
    bool thrown = false;
    try {
      (void)s3::crack_mesh(*b.mesh, opt);
    } catch (const axmp::Error&) {
      thrown = true;
    } catch (const std::exception& x) {
      thrown = true;
      check(false, "outer face: not an axmp::Error: %s", x.what());
    }
    check(thrown, "outer face: a surface face on the outer boundary was accepted");
  }
}

// After one uniform refinement (the engine cracks after it): the "+" side of every child face is the parent's.
void refined() {
  const int n = 4;
  BoxSpec s;
  s.n = n;
  s.seed = 51;
  s.groups = {{10, {plate_x(n, 2, 1, 3)}}, {11, {plate_x(n, 2, 1, 3)}}};
  s.groups[1].rects[0].c = 1;  // a second plate at x = 1/4, "+" on the -x side
  s.groups[1].rects[0].sign = -1;
  Box b = make_box(s);
  b.mesh->UniformRefinement();
  s3::CrackOptions opt;
  opt.surface_attrs = {10, 11};
  s3::Crack c = s3::crack_mesh(*b.mesh, opt);
  check(c.pairs.size() == 2u * 4 * 6, "refined: %zu pairs, expected 48", c.pairs.size());
  long wrong = 0;
  for (const s3::Pair& p : c.pairs) {
    double cp[3], cm[3];
    auto cen = [&](int e, double* x) {
      mfem::Array<int> ev;
      c.mesh->GetElementVertices(e, ev);
      x[0] = x[1] = x[2] = 0;
      for (int i = 0; i < 4; ++i)
        for (int k = 0; k < 3; ++k) x[k] += c.mesh->GetVertex(ev[i])[k] / 4.0;
    };
    cen(p.elem_plus, cp);
    cen(p.elem_minus, cm);
    const double x0 = p.surface == 0 ? 0.5 : 0.25, sg = p.surface == 0 ? 1.0 : -1.0;
    if ((cp[0] - x0) * sg <= 0 || (cm[0] - x0) * sg >= 0) ++wrong;
  }
  check(wrong == 0, "refined: %ld child faces with \"+\" on the wrong side", wrong);
  std::vector<int> nc(b.mesh->GetNV(), 0);
  for (int o : c.vertex_origin) ++nc[o];
  long bad = 0;
  for (int v = 0; v < b.mesh->GetNV(); ++v) {
    const double* x = b.mesh->GetVertex(v);
    // inside the plate and off the two cut corners (|y - z| = 0.25 is the cut, a rim)
    const bool sheet = (std::fabs(x[0] - 0.5) < 1e-12 || std::fabs(x[0] - 0.25) < 1e-12) && x[1] > 0.25 + 1e-12 &&
                       x[1] < 0.75 - 1e-12 && x[2] > 0.25 + 1e-12 && x[2] < 0.75 - 1e-12 &&
                       std::fabs(x[1] - x[2]) < 0.25 - 1e-12;
    if (nc[v] != (sheet ? 2 : 1)) ++bad;
  }
  check(bad == 0, "refined: %ld vertices with the wrong number of copies", bad);
}

// Curved nodes: copied element by element (bitwise), and the two faces of every pair coincide.
void curved() {
  const int n = 8;
  BoxSpec s;
  s.n = n;
  s.seed = 61;
  s.jitter = 0.2;
  s.curved_order = 2;
  s.groups = {{10, {plate_x(n, 4, 2, 6)}}, {12, box_shell(1, 7)}};
  Box b = make_box(s);
  s3::CrackOptions opt;
  opt.surface_attrs = {10, 12};
  s3::Crack c = s3::crack_mesh(*b.mesh, opt);
  mfem::Mesh& M = *c.mesh;
  check(M.GetNodes() != nullptr, "curved: the cracked mesh has no nodes");
  if (!M.GetNodes()) return;
  const mfem::GridFunction& X0 = *b.mesh->GetNodes();
  const mfem::GridFunction& X1 = *M.GetNodes();
  check(X1.FESpace()->GetMaxElementOrder() == 2, "curved: node order %d", X1.FESpace()->GetMaxElementOrder());
  long bad = 0;
  for (int e = 0; e < M.GetNE(); ++e) {
    mfem::Array<int> d0, d1;
    X0.FESpace()->GetElementVDofs(e, d0);
    X1.FESpace()->GetElementVDofs(e, d1);
    mfem::Vector a, b2;
    X0.GetSubVector(d0, a);
    X1.GetSubVector(d1, b2);
    if (a.Size() != b2.Size()) {
      ++bad;
      continue;
    }
    for (int i = 0; i < a.Size(); ++i)
      if (a(i) != b2(i)) {
        ++bad;
        break;
      }
  }
  check(bad == 0, "curved: %ld elements whose nodes changed", bad);
  // pair points: the "-" point from the "+" point by perm, through each boundary element's own map
  const mfem::IntegrationRule& ir = mfem::IntRules.Get(mfem::Geometry::TRIANGLE, 5);
  double worst = 0;
  for (const s3::Pair& p : c.pairs) {
    mfem::IsoparametricTransformation Tp, Tm;
    M.GetBdrElementTransformation(p.bdr_plus, &Tp);
    M.GetBdrElementTransformation(p.bdr_minus, &Tm);
    for (int q = 0; q < ir.GetNPoints(); ++q) {
      const mfem::IntegrationPoint& ip = ir.IntPoint(q);
      const double l[3] = {1 - ip.x - ip.y, ip.x, ip.y};
      double m3[3];
      for (int i = 0; i < 3; ++i) m3[p.perm[i]] = l[i];
      mfem::IntegrationPoint im;
      im.Set2(m3[1], m3[2]);
      mfem::Vector xp(3), xm(3);
      Tp.Transform(ip, xp);
      Tm.Transform(im, xm);
      xp -= xm;
      worst = std::max(worst, xp.Normlinf());
    }
  }
  check(worst <= 1e-12, "curved: the faces of a pair are %.3e apart (tolerance 1e-12 of the unit cube)", worst);
  note("  curved: pair points coincide to %.2e", worst);
}

void groups() {
  // elements 0..9; bodies by element; pairs link elements
  std::vector<int> body = {-1, 0, 0, 1, 2, 2, 3, -1, 4, 5};
  auto pr = [](int a, int b) {
    s3::Pair p;
    p.elem_plus = a;
    p.elem_minus = b;
    p.surface = 0;
    return p;
  };
  std::vector<s3::Pair> pairs = {pr(1, 3), pr(3, 8), pr(4, 5), pr(0, 6), pr(7, 0)};
  int ng = -1;
  std::vector<int> g = s3::cleaning_groups(body, pairs, ng);
  const std::vector<int> want = {0, 0, 1, 2, 0, 3};  // bodies 0, 1, 4 touch across surfaces; 2, 3, 5 alone
  check(ng == 4, "cleaning groups: %d groups, expected 4", ng);
  check(g == want, "cleaning groups: wrong grouping (body 4 -> %d, body 5 -> %d)", g.size() > 4 ? g[4] : -9,
        g.size() > 5 ? g[5] : -9);
  int ng0 = -1;
  std::vector<int> g0 = s3::cleaning_groups(body, {}, ng0);
  check(ng0 == 6 && g0 == std::vector<int>({0, 1, 2, 3, 4, 5}), "cleaning groups without pairs: one per body");
}

}  // namespace
#endif

int main(int argc, char** argv) {
#if !defined(MFEM_USE_MPI)
  std::printf("SKIP: test_thin_surface3d_crack needs an MPI build\n");
  return 77;
#else
  mfem::Mpi::Init(argc, argv);
  try {
    plate_and_shells();
    superconductors();
    other_groups();
    refusals();
    refined();
    curved();
    groups();
  } catch (const std::exception& e) {
    check(false, "exception: %s", e.what());
  }
  return finish("test_thin_surface3d_crack");
#endif
}
