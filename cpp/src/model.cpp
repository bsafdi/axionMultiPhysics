#include "axionmultiphysics/model.hpp"

#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <set>
#include <tuple>
#include "axionmultiphysics/omp_shim.hpp"
#include "axionmultiphysics/adapt.hpp"

#include "axionmultiphysics/conductor.hpp"
#include "axionmultiphysics/core.hpp"
#include "axionmultiphysics/cost.hpp"
#include "bdr_face.hpp"
#include "body_layer.hpp"
#include "magnetic_kernels.hpp"
#include "axionmultiphysics/hts.hpp"
#include "axionmultiphysics/mesh_quality.hpp"
#include "axionmultiphysics/scan.hpp"
#include "axionmultiphysics/units.hpp"
#include "model_errors.hpp"
#include "background_terms.hpp"
#include "newton_fault.hpp"
#include "law_findings.hpp"
#include "plugin_laws.hpp"
#include "newton_marks.hpp"
#include "small_signal.hpp"

namespace axmp {

using axi::cplx;

using namespace axi;
using units::mu0;
using units::pi;

namespace {

struct ElemInfo {
  std::string region;
  const spec::Material* mat = nullptr;
  const spec::Winding* winding = nullptr;  // winding defined on this region
  bool port = false;
};

bool is_sc(const ElemInfo& x) { return x.mat->kind == spec::MaterialKind::Superconductor; }
bool is_cond(const ElemInfo& x) { return x.mat->kind == spec::MaterialKind::Conductor; }

std::vector<ElemInfo> element_info(const spec::Design& d, const Space& sp,
                                   const std::function<std::string(int)>& region_name) {
  const int ne = sp.mesh.GetNE();
  std::vector<ElemInfo> info(ne);
  std::map<std::string, const spec::Winding*> wind_of;
  for (auto& w : d.windings) wind_of[w.region] = &w;
  static const spec::Material vacuum = spec::builtin_materials().at("vacuum");
  for (int e = 0; e < ne; ++e) {
    ElemInfo& x = info[e];
    x.region = region_name(sp.mesh.GetAttribute(e));
    if (x.region == "air") {
      x.mat = &vacuum;
    } else {
      const spec::Region* g = d.find_region(x.region);
      x.mat = &d.materials.at(g->material);
      auto it = wind_of.find(x.region);
      if (it != wind_of.end()) x.winding = it->second;
      x.port = d.pickup && d.pickup->kind == spec::Pickup::Kind::Poloidal && d.pickup->port == x.region;
    }
  }
  return info;
}

// permeability of an element for linear (RF) problems; iron: its initial mu_r unless a field-dependent law is given
double mu_static_of(const ElemInfo& x) {
  const auto* m = x.mat;
  if (m->kind == spec::MaterialKind::Linear || m->kind == spec::MaterialKind::Iron) return mu0 * m->mu_r;
  return mu0;
}

// Lattice of reference points on a triangle (includes vertices and edges).
const mfem::IntegrationRule& lattice(int k) {
  static std::map<int, mfem::IntegrationRule> cache;
  auto it = cache.find(k);
  if (it != cache.end()) return it->second;
  mfem::IntegrationRule ir;
  for (int i = 0; i <= k; ++i)
    for (int j = 0; i + j <= k; ++j) {
      mfem::IntegrationPoint ip;
      ip.Set2(double(i) / k, double(j) / k);
      ip.weight = 0;
      ir.Append(ip);
    }
  return cache[k] = ir;
}

struct Body {
  std::vector<std::string> names;  // regions/curves
  std::vector<int> elements;
  std::vector<int> curve_attrs;
  bool on_axis = false;
};

// Order a set of mesh faces (segments) into connected chains, so that a distributed surface load
// can carry an arc-length coordinate that runs along the surface.  Open chains (sheet edges) are
// started at their free end; closed loops start anywhere.  At a junction of more than two faces
// the walk continues along an arbitrary unused face, so the arc length may jump there.
std::vector<std::vector<int>> order_face_chains(const Space& sp, const std::vector<int>& faces) {
  const mfem::Mesh& m = sp.mesh;
  std::map<int, std::vector<int>> v2f;
  mfem::Array<int> fv;
  for (int f : faces) {
    m.GetFaceVertices(f, fv);
    v2f[fv[0]].push_back(f);
    v2f[fv[1]].push_back(f);
  }
  std::set<int> used;
  std::vector<std::vector<int>> chains;
  auto walk = [&](int f0, int from_vertex) {
    std::vector<int> chain;
    int f = f0, v = from_vertex;
    for (;;) {
      used.insert(f);
      chain.push_back(f);
      m.GetFaceVertices(f, fv);
      const int w = (fv[0] == v) ? fv[1] : fv[0];
      int next = -1;
      for (int g : v2f[w]) {
        if (!used.count(g)) { next = g; break; }
      }
      if (next < 0) break;
      f = next;
      v = w;
    }
    chains.push_back(std::move(chain));
  };
  for (int f : faces) {  // open chains first, from their free end
    if (used.count(f)) continue;
    m.GetFaceVertices(f, fv);
    for (int k = 0; k < 2; ++k) {
      if (v2f[fv[k]].size() == 1) { walk(f, fv[k]); break; }
    }
  }
  for (int f : faces) {  // the rest are closed loops
    if (used.count(f)) continue;
    m.GetFaceVertices(f, fv);
    walk(f, fv[0]);
  }
  return chains;
}

// One sample of a distributed surface load: a piece of the body boundary of length `dl`, its
// azimuthally integrated force (N) and its length-averaged traction (Pa).
struct LoadSample {
  double r = 0, z = 0, s = 0, dl = 0;  // midpoint, arc length at the midpoint, length
  double nr = 0, nz = 0;               // outward unit normal of the body (length-averaged)
  double tr = 0, tz = 0;               // traction, length-averaged (Pa)
  double Fr = 0, Fz = 0;               // azimuthally integrated force on this piece (N)
};

// Superconducting (and, for RF problems, perfectly conducting) bodies:
// connected components of element sets plus sheets sharing vertices.
std::vector<Body> find_bodies(const Space& sp, const MeshBundle& mb, const std::vector<ElemInfo>& info,
                              const spec::Design& d, bool include_conductors, std::vector<int>& body_of_elem,
                              std::map<int, int>& body_of_curve_attr) {
  const int ne = sp.mesh.GetNE();
  auto in = [&](int e) { return is_sc(info[e]) || (include_conductors && is_cond(info[e])); };
  // Thin magnetic layers separate what lies on their two sides (docs/physics/thin_magnetic_layer.md): parts that
  // meet only across a layer face, or at a layer vertex from different sides, are different bodies.
  // Without layers every element is in fan 0 and nothing changes.
  std::vector<char> layer_face;
  {
    std::set<int> layer_attr;
    for (auto& c : d.curves)
      if (c.thin_layer()) layer_attr.insert(mb.attr_of_curve.at(c.name));
    if (!layer_attr.empty()) {
      layer_face.assign(sp.mesh.GetNumFaces(), 0);
      for (int be = 0; be < sp.mesh.GetNBE(); ++be)
        if (layer_attr.count(sp.mesh.GetBdrAttribute(be))) layer_face[checked_bdr_face(sp.mesh, be)] = 1;
    }
  }
  auto crosses = [&](int f) { return layer_face.empty() || !layer_face[f]; };
  int nc = 0;
  // One region on both sides of a layer face stays one body: its copies on the two sides are then tied
  // together, so the region cuts the layer as a crossing sheet does.
  auto joins = [&](int f) {
    if (crosses(f)) return true;
    int e1 = -1, e2 = -1;
    sp.mesh.GetFaceElements(f, &e1, &e2);
    return e1 >= 0 && e2 >= 0 && sp.mesh.GetAttribute(e1) == sp.mesh.GetAttribute(e2);
  };
  std::vector<int> comp = components(sp, in, joins, nc);
  // fan of (vertex, element) at the vertices of layer faces: the elements around the vertex joined across
  // faces that are not layer faces (as the DOF copies are made in PoloidalProblem::set_thin_layers)
  std::map<std::pair<int, int>, int> fan_of;
  std::set<int> end_verts;  // layer vertices with one fan (a layer's end): no vertex unions there
  mfem::Array<int> v;
  if (!layer_face.empty()) {
    std::map<int, std::vector<int>> star;
    std::set<int> lverts;
    mfem::Array<int> fv;
    for (int f = 0; f < sp.mesh.GetNumFaces(); ++f) {
      if (!layer_face[f]) continue;
      sp.mesh.GetFaceVertices(f, fv);
      for (int x : fv) lverts.insert(x);
    }
    for (int e = 0; e < ne; ++e) {
      sp.mesh.GetElementVertices(e, v);
      for (int x : v)
        if (lverts.count(x)) star[x].push_back(e);
    }
    for (auto& [x, els] : star) {
      std::set<int> in_star(els.begin(), els.end());
      int nf = 0;
      for (int e : els) {
        if (fan_of.count({x, e})) continue;
        std::vector<int> stack{e};
        fan_of[{x, e}] = nf;
        while (!stack.empty()) {
          const int y = stack.back();
          stack.pop_back();
          for (auto [nb, f] : sp.nbr[y]) {
            if (nb < 0 || !in_star.count(nb) || fan_of.count({x, nb}) || !crosses(f)) continue;
            fan_of[{x, nb}] = nf;
            stack.push_back(nb);
          }
        }
        ++nf;
      }
      if (nf == 1) end_verts.insert(x);
    }
  }
  auto fan = [&](int x, int e) {
    auto it = fan_of.find({x, e});
    return it == fan_of.end() ? 0 : it->second;
  };
  // union-find over components and curves
  std::vector<int> parent(nc);
  std::iota(parent.begin(), parent.end(), 0);
  std::function<int(int)> find = [&](int a) { return parent[a] == a ? a : parent[a] = find(parent[a]); };
  auto unite = [&](int a, int b) { a = find(a); b = find(b); if (a != b) parent[std::max(a, b)] = std::min(a, b); };
  std::map<std::pair<int, int>, int> vert_comp;  // (vertex, fan) -> node
  for (int e = 0; e < ne; ++e) {
    if (comp[e] < 0) continue;
    sp.mesh.GetElementVertices(e, v);
    for (int x : v) vert_comp[{x, fan(x, e)}] = comp[e];
  }
  std::map<int, int> curve_node;  // curve attr -> node
  for (auto& c : d.curves) {
    auto k = d.materials.at(c.material).kind;
    if (!(k == spec::MaterialKind::Superconductor || (include_conductors && k == spec::MaterialKind::Conductor))) continue;
    int attr = mb.attr_of_curve.at(c.name);
    int node = static_cast<int>(parent.size());
    parent.push_back(node);
    curve_node[attr] = node;
  }
  for (int be = 0; be < sp.mesh.GetNBE(); ++be) {
    auto it = curve_node.find(sp.mesh.GetBdrAttribute(be));
    if (it == curve_node.end()) continue;
    sp.mesh.GetBdrElementVertices(be, v);
    int fe[2] = {-1, -1};
    sp.mesh.GetFaceElements(sp.mesh.GetBdrElementFaceIndex(be), &fe[0], &fe[1]);
    for (int x : v) {
      // Parts that meet only at a layer's end are not joined there: the layer's end is a contact point the
      // model cannot resolve, so two bodies meeting there are refused when their DOFs are tied.
      if (end_verts.count(x)) continue;
      for (int e : fe) {  // a sheet meets a vertex on the side(s) of its face's elements
        if (e < 0) continue;
        const std::pair<int, int> key{x, fan(x, e)};
        auto jt = vert_comp.find(key);
        if (jt != vert_comp.end()) unite(it->second, jt->second);
        else vert_comp[key] = it->second;
      }
    }
  }
  std::map<int, int> root_body;
  std::vector<Body> bodies;
  auto body_of = [&](int node) {
    int rt = find(node);
    auto it = root_body.find(rt);
    if (it != root_body.end()) return it->second;
    root_body[rt] = static_cast<int>(bodies.size());
    bodies.emplace_back();
    return static_cast<int>(bodies.size()) - 1;
  };
  body_of_elem.assign(ne, -1);
  std::vector<std::set<std::string>> names;
  for (int e = 0; e < ne; ++e) {
    if (comp[e] < 0) continue;
    int b = body_of(comp[e]);
    body_of_elem[e] = b;
    bodies[b].elements.push_back(e);
  }
  for (auto& [attr, node] : curve_node) {
    int b = body_of(node);
    body_of_curve_attr[attr] = b;
    bodies[b].curve_attrs.push_back(attr);
  }
  names.resize(bodies.size());
  for (int e = 0; e < ne; ++e) if (body_of_elem[e] >= 0) names[body_of_elem[e]].insert(info[e].region);
  for (auto& c : d.curves) {
    auto it = mb.attr_of_curve.find(c.name);
    if (it != mb.attr_of_curve.end() && body_of_curve_attr.count(it->second)) names[body_of_curve_attr[it->second]].insert(c.name);
  }
  for (size_t b = 0; b < bodies.size(); ++b) bodies[b].names.assign(names[b].begin(), names[b].end());
  // axis contact
  for (int e = 0; e < ne; ++e) {
    if (body_of_elem[e] < 0) continue;
    for (int dd : sp.edofs(e)) if (sp.r[dd] == 0.0) bodies[body_of_elem[e]].on_axis = true;
  }
  mfem::Array<int> bd;
  for (int be = 0; be < sp.mesh.GetNBE(); ++be) {
    auto it = body_of_curve_attr.find(sp.mesh.GetBdrAttribute(be));
    if (it == body_of_curve_attr.end()) continue;
    sp.fes->GetBdrElementDofs(be, bd);
    for (int dd : bd) if (sp.r[dd] == 0.0) bodies[it->second].on_axis = true;
  }
  return bodies;
}

const spec::Superconductor* sc_state(const spec::Design& d, const std::vector<std::string>& names) {
  const spec::Superconductor* found = nullptr;
  for (auto& s : d.superconductors) {
    if (std::find(names.begin(), names.end(), s.body) == names.end()) continue;
    if (found && (found->azimuthal.kind != s.azimuthal.kind || found->azimuthal.value != s.azimuthal.value ||
                  found->poloidal.kind != s.poloidal.kind || found->poloidal.value != s.poloidal.value ||
                  found->azimuthal_slit != s.azimuthal_slit)) {
      throw Error("superconducting parts '" + found->body + "' and '" + s.body +
                      "' touch (one body) but have different states",
                  "/superconductors", "Give touching parts identical states or separate them.");
    }
    found = &s;
  }
  return found;
}

// Tie current-free cavities enclosed by a single body to that body's master.
void tie_enclosed_cavities(const Space& sp, std::vector<ARole>& roles, const std::map<int, int>& sheet_master) {
  const int ne = sp.mesh.GetNE();
  auto in = [&](int e) { return !roles[e].master; };
  auto cross = [&](int f) { return !sheet_master.count(sp.face_bdr_attr[f]); };
  int nc = 0;
  std::vector<int> comp = components(sp, in, cross, nc);
  std::vector<char> open(nc, 0), active(nc, 0);
  std::vector<std::set<int>> adj(nc);
  for (int e = 0; e < ne; ++e) {
    int c = comp[e];
    if (c < 0) continue;
    const ARole& ro = roles[e];
    if (ro.J != 0.0 || ro.bh || ro.nu_at || std::fabs(ro.nu * mu0 - 1.0) > 1e-12) active[c] = 1;
    for (auto [n, f] : sp.nbr[e]) {
      if (roles[n].master) adj[c].insert(roles[n].master_id);
      auto it = sheet_master.find(sp.face_bdr_attr[f]);
      if (it != sheet_master.end()) adj[c].insert(it->second);
    }
  }
  for (int f = 0; f < sp.mesh.GetNumFaces(); ++f) {
    int a = sp.face_bdr_attr[f];
    if (a != kAxisAttr && a != kOuterAttr) continue;
    int e1, e2;
    sp.mesh.GetFaceElements(f, &e1, &e2);
    if (e1 >= 0 && comp[e1] >= 0) open[comp[e1]] = 1;
  }
  // sheets bounding a component also count as adjacency (both sides of the sheet face)
  for (int f = 0; f < sp.mesh.GetNumFaces(); ++f) {
    auto it = sheet_master.find(sp.face_bdr_attr[f]);
    if (it == sheet_master.end()) continue;
    int e1, e2;
    sp.mesh.GetFaceElements(f, &e1, &e2);
    if (e1 >= 0 && comp[e1] >= 0) adj[comp[e1]].insert(it->second);
    if (e2 >= 0 && comp[e2] >= 0) adj[comp[e2]].insert(it->second);
  }
  for (int e = 0; e < ne; ++e) {
    int c = comp[e];
    if (c < 0 || open[c] || active[c] || adj[c].size() != 1) continue;
    roles[e].master = true;
    roles[e].master_id = *adj[c].begin();
  }
}

// ---------------------------------------------------------------- a background field with magnetic regions
// (docs/design_format.md, "Background field"; the reduced formulation evaluates a nonlinear law at the total field)

// An element that responds to a background field: a nonlinear law, or a linear permeability other than mu0 (the
// elements to which the reduced formulation gives a background term).
bool responds_to_background(const ARole& ro) { return !ro.master && (ro.bh != nullptr || ro.nu != 1.0 / mu0); }

// A design with a background field and a nonlinear magnetic law (a region of kind "soft_magnetic"): its stored energy
// is not defined. Decided from the document alone, before anything is meshed.
bool background_with_law(const spec::Design& d) {
  if (d.background.type.empty()) return false;
  for (const auto& g : d.regions) {
    auto it = d.materials.find(g.material);
    if (it != d.materials.end() && it->second.kind == spec::MaterialKind::Iron) return true;
  }
  return false;
}

const char* const kEnergyUndefined =
    "the stored magnetic energy of a design with a background field and a nonlinear magnetic law is not defined";

// A finding as a line of `warnings`: "<code>: <message>".
std::string coded_warning(const spec::EmFinding& f) {
  return f.error.code().empty() ? f.error.message() : f.error.code() + ": " + f.error.message();
}

// "'a'", "'a' and 'b'", "'a', 'b' and 'c'"
std::string quoted_list(const std::vector<std::string>& names) {
  std::string s;
  for (size_t i = 0; i < names.size(); ++i)
    s += (i == 0 ? "" : (i + 1 == names.size() ? " and " : ", ")) + ("'" + names[i] + "'");
  return s;
}

// The tangential background at the edge of a grid's box, from inside (the field the cut removes): the point is clamped
// into the box and moved to the nearest cut side (r = r_hi, z = z_lo, z = z_hi; r = r_lo only off the axis); B_z on an
// r side, B_r on a z side.
double tangential_at_edge(const BackgroundField& bg, double r_lo, double r_hi, double z_lo, double z_hi, double r,
                          double z) {
  r = std::clamp(r, r_lo, r_hi);
  z = std::clamp(z, z_lo, z_hi);
  double best = r_hi - r;
  int side = 0;  // 0: r = r_hi, 1: z = z_hi, 2: z = z_lo, 3: r = r_lo
  if (z_hi - z < best) best = z_hi - z, side = 1;
  if (z - z_lo < best) best = z - z_lo, side = 2;
  if (r_lo > 0 && r - r_lo < best) side = 3;
  double br = 0, bz = 0;
  if (side == 0 || side == 3) {
    bg.B(side == 0 ? r_hi : r_lo, z, br, bz);
    return std::fabs(bz);
  }
  bg.B(r, side == 1 ? z_hi : z_lo, br, bz);
  return std::fabs(br);
}

// A region with magnetic material on the edge of a grid background.
struct RegionCut {
  std::string region;
  bool law = false;       // the region has a nonlinear law
  double B_t = 0;         // the largest tangential background at the cut (T)
};

// What the edge of a grid background does to the magnetic material (elements that respond to the background):
//  - `cut`: the regions, in the design's order, with material on the edge, decided per element and per face, whatever
//    the regions are called: an element whose quadrature points lie on both sides of the edge, or an interior face
//    shared by two magnetic elements (of any regions) of which one lies inside the grid and the other outside. There
//    the background jumps to zero inside magnetic material, a current sheet of B_t / mu0 (A/m), with B_t the largest
//    tangential background at the cut (at the projections of those elements' quadrature points onto the cut side);
//  - `outside`: the regions with magnetic material wholly outside the grid (every quadrature point outside) that no
//    cut touches: that material sees no background at all (the grid's field is zero outside it).
// The side of the box on the axis is not a cut.
struct GridEdgeCheck {
  std::vector<RegionCut> cut;
  std::vector<std::string> outside;
  std::vector<bool> outside_all;  // per region of `outside`: all of its magnetic material (else a part) is outside
};

// An analytic background source (a loop's wire, the point (a, z0) of the meridional plane; a dipole, a point on the
// axis) at least two element diameters from every non-air element (superconducting, magnetic, winding, conductor):
// background.source_in_material otherwise. A superconductor sees the background through its surface only, so its
// interior elements refuse only a source within one of their diameters (a source point inside an element is within
// 0.58 of its diameter of a vertex): one that may run inside the body. Where h |grad B| / |B| of the background on a
// non-air element (a superconductor's surface elements only) exceeds the threshold, the warning
// background.source_near_material. The curves that see the background (superconducting sheets and thin magnetic
// layers) the same way, with h the largest diameter of the elements next to each edge of the curve, reported under the
// curve's name. Returns the largest value per region or curve ({"regions": [...], "threshold"}; null without a
// source).
json background_source_clearance(const Space& sp, const std::vector<ElemInfo>& info, const BackgroundField& bg,
                                 spec::Design& d, const std::map<std::string, int>& attr_of_curve) {
  bool has_source = false;
  for (int k = 0; k < bg.n_terms(); ++k) has_source = has_source || bg.kind(k) == "loop" || bg.kind(k) == "dipole";
  if (!has_source) return nullptr;
  const int ne = sp.mesh.GetNE();
  const RefTable& tab = sp.table(sp.quad_rule());
  PointEval pe;
  mfem::Array<int> vv;
  // a superconductor sees the background through its surface only: its surface elements (a face with a
  // non-superconducting neighbour)
  std::vector<char> sc_surface(ne, 0);
  for (int f = 0; f < sp.mesh.GetNumFaces(); ++f) {
    int e1 = -1, e2 = -1;
    sp.mesh.GetFaceElements(f, &e1, &e2);
    if (e1 < 0 || e2 < 0 || is_sc(info[e1]) == is_sc(info[e2])) continue;
    sc_surface[is_sc(info[e1]) ? e1 : e2] = 1;
  }
  std::map<std::string, double> value, threshold;  // per region (or curve): the largest value, the threshold
  for (int e = 0; e < ne; ++e) {
    const ElemInfo& x = info[e];
    if (x.region == "air" || (x.mat->kind == spec::MaterialKind::Vacuum && !x.winding)) continue;
    sp.mesh.GetElementVertices(e, vv);
    double h = 0, dmin = std::numeric_limits<double>::infinity();
    int term = -1;
    auto nearest = [&](double r, double z) {
      const double p[3] = {r, 0.0, z};
      for (int k = 0; k < bg.n_terms(); ++k) {
        const double dk = bg.term_source_distance(k, p);
        if (dk < dmin) dmin = dk, term = k;
      }
    };
    for (int i = 0; i < vv.Size(); ++i) {
      const double* a = sp.mesh.GetVertex(vv[i]);
      nearest(a[0], a[1]);
      for (int j = i + 1; j < vv.Size(); ++j) {
        const double* b = sp.mesh.GetVertex(vv[j]);
        h = std::max(h, std::hypot(a[0] - b[0], a[1] - b[1]));
      }
    }
    for (int q = 0; q < tab.nq; ++q) {
      sp.eval(e, tab, q, pe);
      nearest(pe.r, pe.z);
    }
    const bool interior = is_sc(x) && !sc_surface[e];
    if (interior && dmin < h)
      throw Error(strcat("the background's ", bg.kind(term), " (", bg.term_path(term), ") passes ", dmin,
                         " m from an interior element of the superconductor '", x.region, "' (", h,
                         " m across): within one element diameter, so it may run inside the body"),
                  bg.term_path(term),
                  "Move the source out of the superconductor. If it lies outside, the body's interior elements are "
                  "coarser than its distance from the body: refine them (the region's mesh_size).",
                  model::codes::background_source_in_material,
                  json{{"region", x.region}, {"distance_m", dmin}, {"element_size_m", h}, {"term", term},
                       {"interior_element", true}}
                      .dump());
    if (!interior && dmin < 2 * h)
      throw Error(strcat("the background's ", bg.kind(term), " (", bg.term_path(term), ") passes ", dmin,
                         " m from an element of the region '", x.region, "' (", h,
                         " m across): within two element diameters of material, where its field is singular or not "
                         "resolved"),
                  bg.term_path(term), "Move the loop or dipole away from the material, or give that source as a meshed "
                                      "winding.",
                  model::codes::background_source_in_material,
                  json{{"region", x.region}, {"distance_m", dmin}, {"element_size_m", h}, {"term", term},
                       {"interior_element", false}}
                      .dump());
    if (interior) continue;
    double gmax = 0, bmax = 0;
    for (int q = 0; q < tab.nq; ++q) {
      sp.eval(e, tab, q, pe);
      double br, bz, a1, a2, a3, a4;
      bg.B(pe.r, pe.z, br, bz);
      bg.dB(pe.r, pe.z, a1, a2, a3, a4);
      const double bor = pe.r > 0 ? br / pe.r : a1;  // the hoop part of the gradient
      gmax = std::max(gmax, std::sqrt(a1 * a1 + a2 * a2 + a3 * a3 + a4 * a4 + bor * bor));
      bmax = std::max(bmax, std::hypot(br, bz));
    }
    if (bmax > 0) value[x.region] = std::max(value[x.region], h * gmax / bmax);
    threshold[x.region] = is_sc(x) ? bgsrc::kSourceResolutionThresholdSuperconductor : bgsrc::kSourceResolutionThreshold2D;
  }
  // superconducting sheets and thin magnetic layers: each edge of the curve, at points along it
  std::map<int, const spec::Curve*> stress_curve;
  for (const auto& c : d.curves)
    if (c.thin_layer() || d.materials.at(c.material).kind == spec::MaterialKind::Superconductor)
      stress_curve[attr_of_curve.at(c.name)] = &c;
  if (!stress_curve.empty()) {
    auto diameter = [&](int e) {
      double h = 0;
      sp.mesh.GetElementVertices(e, vv);
      for (int i = 0; i < vv.Size(); ++i)
        for (int j = i + 1; j < vv.Size(); ++j) {
          const double *a = sp.mesh.GetVertex(vv[i]), *b = sp.mesh.GetVertex(vv[j]);
          h = std::max(h, std::hypot(a[0] - b[0], a[1] - b[1]));
        }
      return h;
    };
    constexpr int kEdgePoints = 8;  // intervals along an edge (its ends included)
    mfem::IntegrationPoint ip;
    mfem::Vector xv(2);
    for (int f = 0; f < sp.mesh.GetNumFaces(); ++f) {
      auto it = stress_curve.find(sp.face_bdr_attr[f]);
      if (it == stress_curve.end()) continue;
      const spec::Curve& c = *it->second;
      int e1 = -1, e2 = -1;
      sp.mesh.GetFaceElements(f, &e1, &e2);
      const double h = std::max(e1 >= 0 ? diameter(e1) : 0.0, e2 >= 0 ? diameter(e2) : 0.0);
      mfem::ElementTransformation* T = sp.mesh.GetFaceTransformation(f);
      std::array<std::array<double, 2>, kEdgePoints + 1> pts;
      double dmin = std::numeric_limits<double>::infinity();
      int term = -1;
      for (int k = 0; k <= kEdgePoints; ++k) {
        ip.x = double(k) / kEdgePoints;
        T->Transform(ip, xv);
        pts[k] = {xv(0), xv(1)};
        const double p[3] = {xv(0), 0.0, xv(1)};
        for (int j = 0; j < bg.n_terms(); ++j) {
          const double dk = bg.term_source_distance(j, p);
          if (dk < dmin) dmin = dk, term = j;
        }
      }
      const std::string what = c.thin_layer() ? "the thin magnetic layer" : "the superconducting sheet";
      if (dmin < 2 * h)
        throw Error(strcat("the background's ", bg.kind(term), " (", bg.term_path(term), ") passes ", dmin, " m from ",
                           what, " '", c.name, "' (the elements next to it ", h,
                           " m across): within two element diameters of the curve, where its field is singular or not "
                           "resolved"),
                    bg.term_path(term),
                    "Move the loop or dipole away from the curve, refine the elements next to it (the curve's "
                    "surface_size), or give that source as a meshed winding.",
                    model::codes::background_source_in_material,
                    json{{"curve", c.name}, {"distance_m", dmin}, {"element_size_m", h}, {"term", term}}.dump());
      double gmax = 0, bmax = 0;
      for (const auto& q : pts) {
        double br, bz, a1, a2, a3, a4;
        bg.B(q[0], q[1], br, bz);
        bg.dB(q[0], q[1], a1, a2, a3, a4);
        const double bor = q[0] > 0 ? br / q[0] : a1;
        gmax = std::max(gmax, std::sqrt(a1 * a1 + a2 * a2 + a3 * a3 + a4 * a4 + bor * bor));
        bmax = std::max(bmax, std::hypot(br, bz));
      }
      if (bmax > 0) value[c.name] = std::max(value[c.name], h * gmax / bmax);
      threshold[c.name] = c.thin_layer() ? bgsrc::kSourceResolutionThreshold2D
                                         : bgsrc::kSourceResolutionThresholdSuperconductor;
    }
  }
  json all = json::array(), regs = json::array();
  std::vector<std::string> names;
  std::string list;
  bool curve_named = false;
  for (const auto& [reg, v] : value) {
    const double t = threshold.at(reg);
    all.push_back({{"region", reg}, {"value", v}, {"threshold", t}});
    if (!(v > t)) continue;
    regs.push_back({{"region", reg}, {"value", v}, {"threshold", t}});
    names.push_back(reg);
    list += strcat(list.empty() ? "" : ", ", "'", reg, "' ", v, " above ", t);
    curve_named = curve_named || attr_of_curve.count(reg);
  }
  if (!names.empty())
    spec::append_finding(
        d, {spec::EmFinding::Kind::warning,
            Error(strcat("an analytic background source is close enough to the ",
                         curve_named ? "regions or curves " : names.size() > 1 ? "regions " : "region ",
                         quoted_list(names), " that the elements there may not resolve its field (h |grad B| / |B|: ",
                         list, ")"),
                  "/background",
                  bgsrc::kSourceNearMaterialHint,
                  model::codes::background_source_near_material, json{{"regions", regs}}.dump())});
  return {{"regions", all}};
}

GridEdgeCheck grid_edge_check(const Space& sp, const std::vector<ElemInfo>& info, const std::vector<ARole>& roles,
                              const BackgroundField& bg, const spec::Design& d) {
  GridEdgeCheck out;
  double r_lo = 0, r_hi = 0, z_lo = 0, z_hi = 0;
  if (!bg.grid_box(r_lo, r_hi, z_lo, z_hi)) return out;
  const int ne = sp.mesh.GetNE();
  const RefTable& tab = sp.table(sp.quad_rule());
  std::vector<double> dmin(ne, std::numeric_limits<double>::infinity()), dmax(ne, -std::numeric_limits<double>::infinity());
  PointEval pe;
  for (int e = 0; e < ne; ++e) {
    if (!responds_to_background(roles[e])) continue;
    for (int q = 0; q < tab.nq; ++q) {
      sp.eval(e, tab, q, pe);
      const double dist = bg.edge_distance(pe.r, pe.z);
      dmin[e] = std::min(dmin[e], dist);
      dmax[e] = std::max(dmax[e], dist);
    }
  }
  std::vector<char> on_cut(ne, 0);
  for (int e = 0; e < ne; ++e)
    if (responds_to_background(roles[e]) && dmin[e] < 0 && dmax[e] > 0) on_cut[e] = 1;  // straddles the edge
  for (int f = 0; f < sp.mesh.GetNumFaces(); ++f) {
    int e1 = -1, e2 = -1;
    sp.mesh.GetFaceElements(f, &e1, &e2);
    if (e1 < 0 || e2 < 0 || !responds_to_background(roles[e1]) || !responds_to_background(roles[e2])) continue;
    auto across = [&](int a, int b) { return (dmax[a] <= 0 && dmin[b] > 0) || (dmax[a] < 0 && dmin[b] >= 0); };
    if (across(e1, e2) || across(e2, e1)) on_cut[e1] = on_cut[e2] = 1;
  }
  struct Acc {
    bool cut = false, outside = false, some_inside = false, law = false;
    double B_t = 0;
  };
  std::map<std::string, Acc> acc;
  for (int e = 0; e < ne; ++e) {
    if (!responds_to_background(roles[e])) continue;
    Acc& a = acc[info[e].region];
    if (dmin[e] > 0 && !on_cut[e]) a.outside = true;
    if (!(dmin[e] > 0)) a.some_inside = true;
    if (!on_cut[e]) continue;
    a.cut = true;
    a.law = a.law || roles[e].bh != nullptr;
    for (int q = 0; q < tab.nq; ++q) {
      sp.eval(e, tab, q, pe);
      // off the default path the grid term's own jump at its cut (a sum's other terms are continuous there)
      const double xq[3] = {pe.r, 0.0, pe.z};
      a.B_t = std::max(a.B_t, bg.legacy() ? tangential_at_edge(bg, r_lo, r_hi, z_lo, z_hi, pe.r, pe.z)
                                          : bg.tangential_at_edge(xq));
    }
  }
  for (const auto& g : d.regions) {
    auto it = acc.find(g.name);
    if (it == acc.end()) continue;
    if (it->second.cut) out.cut.push_back({g.name, it->second.law, it->second.B_t});
    else if (it->second.outside) {
      out.outside.push_back(g.name);
      out.outside_all.push_back(!it->second.some_inside);
    }
    acc.erase(it);
  }
  return out;
}

nlohmann::json cut_details(const std::vector<RegionCut>& cuts) {
  json regions = json::array();
  for (const RegionCut& c : cuts)
    regions.push_back({{"region", c.region}, {"tangential_B_T", c.B_t}, {"sheet_current_A_per_m", c.B_t / mu0}});
  return {{"regions", regions}};
}

// The checks of the background in a design with a nonlinear law (docs/design_format.md, "Nonlinear iron in a background
// field"): their findings, and their values, which static.poloidal.background_checks always holds.
//
// background.not_curl_free: for each magnetic region R, the background's load f_i = int nu_vac B_bg . curl(N_i e_phi)
// tested with the shape functions i supported inside R (every adjacent element in R; not on the axis), against
// m_i = int N_i, over R's quadrature points (per radian, r dr dz): J_R = |f| / |m| is the equivalent azimuthal current
// density (|curl B_bg| / mu0 for a uniform curl, f = J m), K_R = J_R t_R the sheet over R's thickness t_R = 2 A_R / P_R
// (meridional area and perimeter, the part on the axis left out), and mu0 K_R the scale of the field it changes. A
// region without such shape functions (one element across) is not evaluated, and says so. Reported when mu0 K_R exceeds
// 1 % of the reference field: the smallest RMS |B_tot| over the named regions that are neither magnetic nor
// superconducting (the quiet volumes the user can name), or, without one, over the magnetic regions.
//
// background.cancellation: where the reaction cancels the background (a shielded volume), the computed field is a
// small difference of the two, and the background's shape enters its error through the reaction's approximation:
// writing u = -c A_bg + u_s with the cancelled fraction c = clip(-<curl u, B_bg> / <B_bg, B_bg>, 0, 1), that part of the
// error is c |B_bg - curl(I_h A_bg)|, with I_h A_bg the nodal interpolant of A_bg = psi_bg / r (0 on the axis) in the
// static problem's space. The indicator is c |B_bg - curl(I_h A_bg)| / |B_tot| over the patch of each element and its
// face neighbours (r-weighted L2 sums, so that a pointwise field null does not fire it), over every solved element that
// is not superconducting, the unnamed air included, of the patches that lie wholly inside the grid (a grid's edge,
// where A_bg jumps to zero, is no shielding error) and are shielded (RMS |B_tot| below half the RMS |B_bg| on the
// patch: elsewhere, inside a winding whose field is the background for example, the reaction does not carry -A_bg and
// the background's interpolation error is not amplified); the largest patch value is reported with its place. It is a
// lower estimate of the error of the shielded field, not a bound (the reaction's own multipoles are not in it).
// Reported above 1 %.
struct BackgroundChecks {
  std::vector<spec::EmFinding> findings;
  json values;
};

BackgroundChecks background_checks(const Space& sp, const std::vector<ElemInfo>& info, const std::vector<ARole>& roles,
                                   const BackgroundField& bg, const spec::Design& d,
                                   const std::function<void(int, const PointEval&, double&, double&)>& total) {
  const double kThreshold = 1e-2;
  const int ne = sp.mesh.GetNE(), nd = sp.ndof();
  std::map<std::string, int> rid;
  std::vector<std::string> names;
  for (const auto& g : d.regions)
    if (rid.emplace(g.name, static_cast<int>(names.size())).second) names.push_back(g.name);
  const int nr = static_cast<int>(names.size());
  std::vector<int> reg(ne, -1);
  std::vector<char> magnetic(nr, 0), solved(nr, 0);
  for (int e = 0; e < ne; ++e) {
    auto it = rid.find(info[e].region);
    if (it == rid.end()) continue;
    const int R = reg[e] = it->second;
    if (roles[e].master) continue;
    solved[R] = 1;
    if (responds_to_background(roles[e])) magnetic[R] = 1;
  }
  // the region whose every element around DOF i is magnetic and in it (-1: none, or several)
  std::vector<int> dof_reg(nd, -2);
  for (int e = 0; e < ne; ++e) {
    const int R = (reg[e] >= 0 && magnetic[reg[e]] && !roles[e].master) ? reg[e] : -1;
    for (int i : sp.edofs(e)) dof_reg[i] = (dof_reg[i] == -2 || dof_reg[i] == R) ? R : -1;
  }
  std::vector<double> a_bg(nd, 0.0);  // I_h A_bg
  for (int i = 0; i < nd; ++i)
    if (sp.r[i] > sp.rtol) a_bg[i] = bg.psi(sp.r[i], sp.z[i]) / sp.r[i];
  // per element: <B_bg, B_bg>, <curl u, B_bg>, |B_bg - curl(I_h A_bg)|^2, |B_tot|^2 (r-weighted)
  std::vector<double> s_bb(ne, 0.0), s_ub(ne, 0.0), s_err(ne, 0.0), s_tt(ne, 0.0);
  // elements wholly inside a grid's box (every quadrature point and node; always, for a uniform background): only
  // there does the interpolant represent the background (A_bg jumps to zero at the edge)
  std::vector<char> in_grid(ne, 1);
  std::vector<double> f(nd, 0.0), m(nd, 0.0), tot2(nr, 0.0), wsum(nr, 0.0), area(nr, 0.0), perim(nr, 0.0);
  const double nu0 = 1.0 / mu0;
  const RefTable& tab = sp.table(sp.quad_rule());
  PointEval pe;
  for (int e = 0; e < ne; ++e) {
    if (roles[e].master) continue;
    const int R = reg[e];
    if (R >= 0) area[R] += element_area(sp, e);
    const auto& dofs = sp.edofs(e);
    for (int q = 0; q < tab.nq; ++q) {
      sp.eval(e, tab, q, pe);
      const double wr = pe.w * pe.r;
      double br0 = 0, bz0 = 0, Br = 0, Bz = 0, hr = 0, hz = 0;
      bg.B(pe.r, pe.z, br0, bz0);
      total(e, pe, Br, Bz);
      const double tt = Br * Br + Bz * Bz;
      if (R >= 0) {
        tot2[R] += wr * tt;
        wsum[R] += wr;
      }
      for (size_t k = 0; k < dofs.size(); ++k) {
        const int i = dofs[k];
        const double bri = -pe.dN[2 * k + 1], bzi = pe.dN[2 * k] + pe.N[k] / pe.r;
        hr += a_bg[i] * bri;
        hz += a_bg[i] * bzi;
        if (R >= 0 && dof_reg[i] == R && sp.r[i] > sp.rtol) {
          f[i] += wr * nu0 * (br0 * bri + bz0 * bzi);
          m[i] += wr * pe.N[k];
        }
      }
      if (bg.edge_distance(pe.r, pe.z) >= 0) in_grid[e] = 0;
      s_bb[e] += wr * (br0 * br0 + bz0 * bz0);
      s_ub[e] += wr * ((Br - br0) * br0 + (Bz - bz0) * bz0);  // curl u = B_tot - B_bg
      s_err[e] += wr * ((br0 - hr) * (br0 - hr) + (bz0 - hz) * (bz0 - hz));
      s_tt[e] += wr * tt;
    }
  }
  // perimeters of the named regions (without the axis)
  mfem::Array<int> fv;
  for (int fc = 0; fc < sp.mesh.GetNumFaces(); ++fc) {
    int e1 = -1, e2 = -1;
    sp.mesh.GetFaceElements(fc, &e1, &e2);
    const int r1 = e1 >= 0 ? reg[e1] : -1, r2 = e2 >= 0 ? reg[e2] : -1;
    if (r1 == r2) continue;
    sp.mesh.GetFaceVertices(fc, fv);
    const double* a = sp.mesh.GetVertex(fv[0]);
    const double* b = sp.mesh.GetVertex(fv[1]);
    if (a[0] <= sp.rtol && b[0] <= sp.rtol) continue;  // on the axis
    const double len = std::hypot(a[0] - b[0], a[1] - b[1]);
    if (r1 >= 0) perim[r1] += len;
    if (r2 >= 0) perim[r2] += len;
  }
  BackgroundChecks out;
  auto rms = [&](int R) { return wsum[R] > 0 ? std::sqrt(tot2[R] / wsum[R]) : 0.0; };
  // ---- not curl-free
  double B_ref = std::numeric_limits<double>::infinity();
  int ref_region = -1;  // the region that sets the reference
  for (int R = 0; R < nr; ++R)
    if (solved[R] && !magnetic[R] && rms(R) < B_ref) B_ref = rms(R), ref_region = R;
  const bool quiet_named = std::isfinite(B_ref);
  if (!quiet_named)
    for (int R = 0; R < nr; ++R)
      if (solved[R] && magnetic[R] && rms(R) < B_ref) B_ref = rms(R), ref_region = R;
  const json ref_name = ref_region >= 0 ? json(names[ref_region]) : json(nullptr);
  std::vector<double> fn2(nr, 0.0), mn2(nr, 0.0);
  for (int i = 0; i < nd; ++i)
    if (dof_reg[i] >= 0) {
      fn2[dof_reg[i]] += f[i] * f[i];
      mn2[dof_reg[i]] += m[i] * m[i];
    }
  json curl_values = json::array(), curl_regions = json::array();
  std::vector<std::string> curl_names;
  for (int R = 0; R < nr; ++R) {
    if (!magnetic[R]) continue;
    if (!(mn2[R] > 0)) {
      curl_values.push_back({{"region", names[R]}, {"evaluated", false},
                             {"why", "no shape function lies wholly inside the region (one element across)"}});
      continue;
    }
    const double J = std::sqrt(fn2[R] / mn2[R]);
    const double t = perim[R] > 0 ? 2.0 * area[R] / perim[R] : 0.0;
    const double K = J * t, field = mu0 * K;
    json v = {{"region", names[R]}, {"evaluated", true}, {"current_density_A_per_m2", J},
              {"sheet_current_A_per_m", K}, {"field_T", field}, {"reference_field_T", B_ref},
              {"reference_region", ref_name}};
    curl_values.push_back(v);
    if (!(field > kThreshold * B_ref)) continue;
    curl_names.push_back(names[R]);
    v.erase("evaluated");
    curl_regions.push_back(v);
  }
  if (!curl_names.empty())
    out.findings.push_back(
        {spec::EmFinding::Kind::warning,
         Error(strcat("the background field is not curl-free inside the magnetic region", curl_names.size() > 1 ? "s " : " ",
                      quoted_list(curl_names),
                      ": inside magnetic material its curl acts as a current, whose field over the region's thickness "
                      "(a scale, in the details) exceeds 1 % of the reference field ",
                      B_ref, " T, the RMS field of the region '", ref_region >= 0 ? names[ref_region] : std::string(),
                      quiet_named ? "', the quietest named non-magnetic region"
                                  : "', a magnetic region: no non-magnetic region is named",
                      ")"),
               "/background",
               std::string("A background must be a vacuum field (curl-free) wherever there is magnetic material: check the "
                           "grid's data, its units and its spacing (the curl of the bicubic flux function is its "
                           "interpolation error, which falls with the spacing).") +
                   (quiet_named ? "" : " Name the volume whose field matters (for example a shielded bore) as a region, "
                                       "so that the check compares with its field."),
               model::codes::background_not_curl_free, json{{"regions", curl_regions}}.dump())});
  // ---- cancellation, per patch (an element and its face neighbours), over the shielded patches wholly inside the
  // grid: at a grid's edge the interpolant's jump is a feature of the truncation, not an error of the shielded field
  // (and in magnetic material the edge is the grid-edge check's)
  for (int e = 0; e < ne; ++e)
    if (!roles[e].master && in_grid[e])
      for (int i : sp.edofs(e))
        if (bg.edge_distance(sp.r[i], sp.z[i]) >= 0) {
          in_grid[e] = 0;
          break;
        }
  double worst = 0;
  int worst_e = -1;
  std::map<int, double> by_region;  // region index (-1: the unnamed air) -> largest patch value
  for (int e = 0; e < ne; ++e) {
    if (roles[e].master || !in_grid[e]) continue;
    double bb = s_bb[e], ub = s_ub[e], er = s_err[e], tt = s_tt[e];
    bool inside = true;
    for (auto [n, fc] : sp.nbr[e]) {
      (void)fc;
      if (roles[n].master) continue;
      inside = inside && in_grid[n];
      bb += s_bb[n];
      ub += s_ub[n];
      er += s_err[n];
      tt += s_tt[n];
    }
    if (!inside || !(bb > 0) || !(tt > 0)) continue;
    if (!(tt < 0.25 * bb)) continue;  // shielded patches only: RMS |B_tot| below half the RMS |B_bg|
    const double c = std::clamp(-ub / bb, 0.0, 1.0);
    const double v = c * std::sqrt(er / tt);
    double& rv = by_region[reg[e]];
    rv = std::max(rv, v);
    if (v > worst) worst = v, worst_e = e;
  }
  auto region_label = [&](int R) { return R >= 0 ? json(names[R]) : json(nullptr); };
  json canc = {{"max", worst}};
  double wr_c = 0, wz_c = 0;
  if (worst_e >= 0) {
    element_center(sp, worst_e, wr_c, wz_c);
    canc["r_m"] = wr_c;
    canc["z_m"] = wz_c;
    canc["region"] = region_label(reg[worst_e]);
  }
  json canc_values = json::array(), canc_regions = json::array();
  for (const auto& [R, v] : by_region) {
    canc_values.push_back({{"region", region_label(R)}, {"max", v}});
    if (v > kThreshold) canc_regions.push_back({{"region", region_label(R)}, {"relative_error", v}});
  }
  canc["regions"] = canc_values;
  if (worst > kThreshold) {
    const std::string where_text =
        reg[worst_e] >= 0 ? "region '" + names[reg[worst_e]] + "'" : std::string("the unnamed vacuum");
    json details = {{"max", worst}, {"r_m", wr_c}, {"z_m", wz_c}, {"region", region_label(reg[worst_e])},
                    {"regions", canc_regions}};
    out.findings.push_back(
        {spec::EmFinding::Kind::warning,
         Error(strcat("where the reaction cancels the background (a shielded volume), the background's interpolation "
                      "error in the finite-element space, weighted by the cancelled fraction, reaches ",
                      worst, " of the total field (near r = ", wr_c, " m, z = ", wz_c, " m, in ", where_text,
                      "): the computed field there is a small difference of the background and the reaction, and this "
                      "is a lower estimate of its relative error, not a bound"),
               "/background",
               "Refine the mesh in and around the shielded volume, or raise mesh.order; "
               "static.poloidal.background_checks holds the values per region.",
               model::codes::background_cancellation, details.dump())});
  }
  out.values = {{"threshold", kThreshold},
                {"not_curl_free", {{"reference_field_T", B_ref},
                                   {"reference_region", ref_name},
                                   {"reference", quiet_named ? "the smallest RMS |B| of a named non-magnetic region"
                                                             : "the smallest RMS |B| of a magnetic region (no "
                                                               "non-magnetic region is named)"},
                                   {"regions", curl_values}}},
                {"cancellation", canc}};
  return out;
}

}  // namespace

AxiModel::AxiModel(spec::Design d) : d_(std::move(d)) {
  AXMP_REQUIRE(d_.symmetry != "xsec", "a cross-section (\"symmetry\": \"xsec\") design is solved by XsecModel, not "
              "by the axisymmetric engine", "/symmetry", "Use Design.solve() (Python) or `axmp solve`, which dispatch on "
              "the symmetry.");
}
AxiModel::~AxiModel() = default;

std::string AxiModel::region_name(int attr) const {
  auto it = mb_.region_of_attr.find(attr);
  return it == mb_.region_of_attr.end() ? std::string("?") : it->second;
}

std::string AxiModel::mesh_note(bool thrown) {
  const mesh_quality::Summary q = mesh_quality::scan(*mb_.mesh, 5);
  auto region = [this](int a) {
    auto it = mb_.region_of_attr.find(a);
    return it == mb_.region_of_attr.end() ? strcat("attribute ", a) : it->second;
  };
  mesh_quality::DescribeOptions opt;
  opt.three_d = false;
  if (thrown) {
    opt.listed_in.clear();  // a thrown error writes no results
  } else {
    mb_.info["worst_elements"] = mesh_quality::to_json(q, region);
  }
  return mesh_quality::describe(q, region, opt);
}

namespace {

// AXMP_AXI_MAX_NEWTON caps the static poloidal Newton iterations (default 60, PoloidalProblem::solve's); tests use it
// to drive the non-converged path and its mesh check. Checked before meshing (AxiModel::mesh) and read at the solve.
int axi_max_newton() {
  const char* s = std::getenv("AXMP_AXI_MAX_NEWTON");
  if (!s || !*s) return 60;
  char* end = nullptr;
  errno = 0;
  const long v = std::strtol(s, &end, 10);
  AXMP_REQUIRE(end != s && *end == '\0' && errno != ERANGE && v >= 1 && v <= 1000,
              strcat("AXMP_AXI_MAX_NEWTON='", s, "' is not an integer from 1 to 1000"), "",
              "Unset it, or give the cap on the static poloidal Newton iterations.");
  return static_cast<int>(v);
}

}  // namespace

void AxiModel::run(const SolveOptions& o) {
  // the design's magnetic-law plug-ins: refused, or loaded and checked, before anything is meshed
  if (!o.mesh_only) plugin_laws::prepare(d_, o.allow_plugins);
  run_solves(o);
  const json plugins = plugin_laws::results(d_);
  if (!plugins.is_null()) results_["plugins"] = plugins;
}

void AxiModel::run_solves(const SolveOptions& o) {
  const auto& ad = d_.mesh.adapt;
  // a static nonlinear solve that did not converge: results written and marked (newton_marks.hpp)
  auto mark = [this]() {
    if (newton_reason_.empty()) return;
    const bool law_out = newton_reason_ == "law_out_of_range";
    newton::mark_not_converged(results_, newton_reason_, law_out ? "law_out_of_range" : "not_converged", law_out ? law_lead_ : "");
  };
  if (ad.cycles <= 0) {
    mesh(o);
    solve(o);
    mark();
    return;
  }
  // The stored energy of a design with a background field and a nonlinear law is not defined: a watch list that
  // names W_mag is refused before anything is solved, and the default list watches the reaction's secant form in its
  // place (with a finding).
  if (ad.watch_given && std::find(ad.watch.begin(), ad.watch.end(), "W_mag") != ad.watch.end() &&
      background_with_law(d_))
    throw Error(std::string("mesh.adapt.watch names W_mag, but ") + kEnergyUndefined, "/mesh/adapt/watch",
                "Watch Psi, L_p or Gamma (the pickup's surface-loss factors) instead, or leave the watch list out "
                "(it then watches Psi, L_p and the reaction's secant form, static.poloidal.reaction_secant_form_J).",
                model::codes::static_energy_undefined);
  std::vector<std::string> watch = ad.watch;
  bool replaced = false;
  std::string nothing;  // why the watched quantities cannot converge (none is nonzero), when that is so
  // adaptive refinement: re-mesh with target sizes from the error indicators until Psi, L_p and W_mag settle
  SolveOptions oc = o;
  json hist = json::array();
  bool converged = false;
  std::string why;
  for (int cyc = 0;; ++cyc) {
    mesh(oc);
    solve(oc);
    const std::vector<double> eta2 = error_indicators();
    double tot = 0;
    for (double x : eta2) tot += x;
    if (energy_undefined_ && !ad.watch_given && !replaced) {
      std::replace(watch.begin(), watch.end(), std::string("W_mag"), std::string("reaction_secant_form"));
      replaced = true;
    }
    json row = adapt_row(cyc, sp_->mesh.GetNE(), static_cast<long>(sp_->ndof()), results_, std::sqrt(tot));
    if (!hist.empty()) {
      // a design whose stored energy is not defined learns when nothing it watches can converge; every other design
      // keeps the stopping test it had
      const double change = adapt_change(hist.back(), row, watch, energy_undefined_ ? &nothing : nullptr);
      row["max_relative_change"] = change;
      if (change < ad.tol) converged = true;
    }
    hist.push_back(row);
    log(1, strcat("adaptive cycle ", cyc, ": ", row["elements"].get<int>(), " elements, estimated error ",
                  std::sqrt(tot), row.contains("max_relative_change")
                                      ? strcat(", change ", row["max_relative_change"].get<double>()) : std::string()));
    if (converged) break;
    if (!nothing.empty()) {  // refining further cannot settle quantities that are all zero
      why = "adaptive refinement stopped: " + nothing;
      break;
    }
    if (cyc >= ad.cycles) {
      why = "adaptive refinement stopped after " + std::to_string(ad.cycles) + " cycles before the quantities settled";
      break;
    }
    // target sizes: equidistribute a reduced error, error per element ~ h^(p+1) in 2D
    const Space& sp = *sp_;
    const int ne = sp.mesh.GetNE(), p = sp.order;
    const double eta_t2 = ad.reduction * ad.reduction * tot / std::max(ne, 1);
    std::vector<double> hnew(ne);
    double projected = 0;
    for (int e = 0; e < ne; ++e) {
      const double h = std::sqrt(2.0 * element_area(sp, e));
      double f = eta2[e] > 0 ? std::pow(eta_t2 / eta2[e], 0.5 / (p + 1)) : 1.0;
      f = std::clamp(f, 0.25, 1.0);
      hnew[e] = h * f;
      projected += 1.0 / (f * f);
    }
    if (projected > ad.max_elements) {
      const double g = std::sqrt(projected / ad.max_elements);
      for (double& h : hnew) h *= g;
      why = "adaptive refinement limited by mesh.adapt.max_elements";
    }
    // node values: smallest target of the adjacent elements; triangles with their vertex coordinates
    std::vector<double> hv(sp.mesh.GetNV(), 1e300);
    mfem::Array<int> vv;
    for (int e = 0; e < ne; ++e) {
      sp.mesh.GetElementVertices(e, vv);
      for (int v : vv) hv[v] = std::min(hv[v], hnew[e]);
    }
    const std::string path = oc.workdir + "/adapt_size_" + std::to_string(cyc) + ".bin";
    {
      std::ofstream f(path, std::ios::binary);
      const int32_t nn = 3;
      const int64_t cnt = ne;
      f.write(reinterpret_cast<const char*>(&nn), sizeof nn);
      f.write(reinterpret_cast<const char*>(&cnt), sizeof cnt);
      for (int e = 0; e < ne; ++e) {
        sp.mesh.GetElementVertices(e, vv);
        double rec[12];
        for (int k = 0; k < 3; ++k) {
          const double* x = sp.mesh.GetVertex(vv[k]);
          rec[3 * k] = x[0];
          rec[3 * k + 1] = x[1];
          rec[3 * k + 2] = 0.0;
          rec[9 + k] = hv[vv[k]];
        }
        f.write(reinterpret_cast<const char*>(rec), sizeof rec);
      }
    }
    oc.size_field_file = path;
  }
  results_["adapt"] = {{"converged", converged}, {"tolerance", ad.tol}, {"watch", watch}, {"history", hist}};
  if (!nothing.empty()) results_["adapt"]["reason"] = nothing;
  if (!converged && !why.empty()) results_["warnings"].push_back(why);
  if (replaced) {
    spec::EmFinding f{spec::EmFinding::Kind::warning,
                      Error(std::string("adaptive refinement watches the reaction's secant form "
                                        "(static.poloidal.reaction_secant_form_J) in place of W_mag: ") +
                                kEnergyUndefined,
                            "/mesh/adapt/watch",
                            "List the quantities to watch in mesh.adapt.watch (Psi, L_p, Gamma) to choose them; W_mag "
                            "cannot be watched for this design.",
                            model::codes::static_energy_undefined)};
    results_["warnings"].push_back(coded_warning(f));
    spec::append_finding(d_, std::move(f));
    spec::write_findings(results_, d_.findings);
  }
  mark();
}

std::vector<double> AxiModel::error_indicators() const {
  const Space& sp = *sp_;
  const mfem::Mesh& m = sp.mesh;
  const int ne = m.GetNE();
  // field components per point: static (Br, Bz, Bphi) and pickup per ampere (pBr, pBz, pBphi)
  auto comps = [&](int e, const PointEval& pe, double v[6]) {
    Sample s = eval_pe(e, pe);
    v[0] = s.Br;
    v[1] = s.Bz;
    v[2] = s.Bphi;
    v[3] = s.pBr;
    v[4] = s.pBz;
    v[5] = s.pBphi;
  };
  // recovered vertex values per (vertex, region attribute): averages of the element values at the vertex
  std::map<std::pair<int, int>, std::array<double, 7>> rec;
  mfem::Array<int> vv;
  PointEval pe;
  const mfem::IntegrationRule* verts = mfem::Geometries.GetVertices(mfem::Geometry::TRIANGLE);
  for (int e = 0; e < ne; ++e) {
    m.GetElementVertices(e, vv);
    const int a = m.GetAttribute(e);
    for (int k = 0; k < 3; ++k) {
      sp.eval_at(e, verts->IntPoint(k), pe);
      double v[6];
      comps(e, pe, v);
      auto& r = rec[{vv[k], a}];
      for (int i = 0; i < 6; ++i) r[i] += v[i];
      r[6] += 1;
    }
  }
  const mfem::IntegrationRule& ir = mfem::IntRules.Get(mfem::Geometry::TRIANGLE, 2 * sp.order + 2);
  std::vector<double> el(ne), ep(ne);
  double nl = 0, np = 0;
  for (int e = 0; e < ne; ++e) {
    m.GetElementVertices(e, vv);
    const int a = m.GetAttribute(e);
    std::array<double, 7> rv[3];
    for (int k = 0; k < 3; ++k) rv[k] = rec[{vv[k], a}];
    for (int q = 0; q < ir.GetNPoints(); ++q) {
      const mfem::IntegrationPoint& ip = ir.IntPoint(q);
      sp.eval_at(e, ip, pe);
      double v[6];
      comps(e, pe, v);
      const double lam[3] = {1 - ip.x - ip.y, ip.x, ip.y};
      const double w = ip.weight * element_area(sp, e) * 2 * pe.r;  // r dA (reference triangle area 1/2)
      for (int i = 0; i < 6; ++i) {
        double star = 0;
        for (int k = 0; k < 3; ++k) star += lam[k] * rv[k][i] / std::max(rv[k][6], 1.0);
        const double d = v[i] - star;
        (i < 3 ? el[e] : ep[e]) += d * d * w;
        (i < 3 ? nl : np) += v[i] * v[i] * w;
      }
    }
  }
  std::vector<double> eta2(ne);
  for (int e = 0; e < ne; ++e) eta2[e] = (nl > 0 ? el[e] / nl : 0.0) + (np > 0 ? ep[e] / np : 0.0);
  return eta2;
}

void AxiModel::mesh(const SolveOptions& o) {
  (void)axi_max_newton();  // a bad value is reported before meshing
  (void)newton::test_fault();
  MeshOptions mo;
  mo.workdir = o.workdir;
  mo.mesher = o.mesher;
  mo.verbose = o.verbose;
  mo.size_field_file = o.size_field_file;
  drop_mechanics();
  mb_ = build_mesh(d_, mo);
  int order = o.order > 0 ? o.order : d_.mesh.order;
  sp_ = std::make_unique<Space>(*mb_.mesh, order);
}

void AxiModel::set_mesh(MeshBundle mb, int order) {
  drop_mechanics();
  mb_ = std::move(mb);
  sp_ = std::make_unique<Space>(*mb_.mesh, order > 0 ? order : d_.mesh.order);
}

void AxiModel::freeze_poloidal(std::vector<double> y_lab, std::vector<double> ic_lab, std::vector<double> y_pick,
                               std::vector<double> ic_pick) {
  frozen_ = true;
  frozen_y_lab_ = std::move(y_lab);
  frozen_ic_lab_ = std::move(ic_lab);
  frozen_y_pick_ = std::move(y_pick);
  frozen_ic_pick_ = std::move(ic_pick);
}

// A breakdown deep in an engine (SolverFailure) is rethrown with the mesh check, which names the region.
void AxiModel::solve(const SolveOptions& o) try {
  AXMP_REQUIRE(sp_ != nullptr, "call mesh() before solve()");
  // One finding list per solve: the design's own findings, then this solve's (a re-solve replaces them).
  if (findings_base_ < 0) findings_base_ = static_cast<long>(d_.findings.size());
  d_.findings.erase(d_.findings.begin() + findings_base_, d_.findings.end());
  energy_undefined_ = false;
  poloidal_law_finite_ = true;
  newton_reason_.clear();
  law_lead_.clear();
  static_state_factor_ = 1.0;
  mb_.info.erase("worst_elements");  // a check from an earlier solve, or copied with the mesh bundle
  Timer timer;
  const Space& sp = *sp_;
  const int ne = sp.mesh.GetNE();
  I_pick_ = o.pickup_current;

  // ------------------------------------------------------------ element info
  std::vector<ElemInfo> info = element_info(d_, sp, [this](int a) { return region_name(a); });
  // region areas (for winding current densities)
  std::map<std::string, double> area;
  for (int e = 0; e < ne; ++e) area[info[e].region] += element_area(sp, e);

  // the law of each iron material, and its isotropic view (every law the engines take is isotropic)
  laws_.clear();
  bh_of_material_.clear();
  std::map<std::string, const MagneticLaw*> law_of_material;
  std::map<std::string, const BHLaw*> bh_of;
  for (auto& [name, m] : d_.materials) {
    if (m.kind == spec::MaterialKind::Iron) {
      laws_.push_back(make_law(m.bh));
      law_of_material[name] = laws_.back().get();
      bh_of[name] = laws_.back()->isotropic();
      bh_of_material_[name] = bh_of[name];
    }
  }
  auto mat_name = [&](int e) -> std::string {
    if (info[e].region == "air") return "vacuum";
    return d_.find_region(info[e].region)->material;
  };

  auto circuit_of = [&](const std::string& name) -> const spec::Circuit* {
    for (auto& c : d_.circuits) if (c.name == name) return &c;
    return nullptr;
  };
  // azimuthal current density of a winding (persistent circuits: solved, 0 here)
  auto winding_J = [&](const spec::Winding& w) -> double {
    if (w.circuit.empty()) return w.ampere_turns / area[w.region];
    const spec::Circuit* c = circuit_of(w.circuit);
    if (c->kind == spec::Circuit::Kind::Current) return w.turns * c->current / area[w.region];
    return 0.0;
  };
  // persistent circuits as solver unknowns; rf: linkage change conserved (0)
  auto circuit_coils = [&](bool rf) {
    std::vector<CircuitCoil> out;
    for (auto& c : d_.circuits) {
      if (c.kind != spec::Circuit::Kind::Persistent) continue;
      CircuitCoil cc;
      cc.name = c.name;
      cc.flux_linkage = rf ? 0.0 : c.flux_linkage;
      for (auto& w : d_.windings) {
        if (w.circuit != c.name) continue;
        CircuitCoil::Part part;
        part.turns = w.turns;
        part.area = area[w.region];
        for (int e = 0; e < ne; ++e) if (info[e].region == w.region) part.elements.push_back(e);
        cc.parts.push_back(part);
      }
      out.push_back(cc);
    }
    return out;
  };
  bg_ = BackgroundField(d_.background);
  // magnetic material in a region (iron, or linear with mu_r != 1): the static problems then report a co-energy
  const bool magnetic_regions = std::any_of(d_.regions.begin(), d_.regions.end(), [&](const spec::Region& g) {
    const spec::Material& mt = d_.materials.at(g.material);
    return mt.kind == spec::MaterialKind::Iron || (mt.kind == spec::MaterialKind::Linear && mt.mu_r != 1.0);
  });
  const bool has_az = bg_.active() || std::any_of(d_.windings.begin(), d_.windings.end(), [&](auto& w) {
    return w.type == spec::WindingType::Azimuthal && winding_J(w) != 0;
  }) || std::any_of(d_.circuits.begin(), d_.circuits.end(), [](auto& c) {
    return c.kind == spec::Circuit::Kind::Persistent && c.flux_linkage != 0;
  });
  const bool has_sc_flux = std::any_of(d_.superconductors.begin(), d_.superconductors.end(), [](auto& s) {
    return s.azimuthal.value != 0.0;
  });
  const bool has_pol = std::any_of(d_.windings.begin(), d_.windings.end(),
                                   [](auto& w) { return w.type == spec::WindingType::Poloidal && w.ampere_turns != 0; });
  json warnings = json::array();
  // The continuation of an object-form B-H law at the converged state of one problem: its findings (also as coded
  // warnings), and, for a law declared out_of_range "error", the mark of the results (a solve that did not converge
  // keeps its own reason). `record` is the problem's record, which gains the reason.
  auto report_law_use = [&](const char* problem, const std::vector<law_report::RegionCount>& counts, json* record) {
    law_report::Outcome o = law_report::converged_state(d_, problem, counts);
    for (spec::EmFinding& f : o.findings) {
      warnings.push_back(coded_warning(f));
      spec::append_finding(d_, std::move(f));
    }
    if (!o.lead.empty() && newton_reason_.empty()) {
      newton_reason_ = "law_out_of_range";
      law_lead_ = o.lead;
      if (record) (*record)["reason"] = "law_out_of_range";
    }
  };
  {
    // The toroidal-field (G = r H_phi) problems do not model zero-thickness sheets yet.
    const bool g_pickup = d_.pickup && d_.pickup->kind == spec::Pickup::Kind::Poloidal;
    if (!d_.curves.empty() && (has_pol || g_pickup)) {
      const bool layer = d_.curves.front().thin_layer();
      throw Error(strcat(layer ? "thin magnetic layer '" : "zero-thickness sheet '", d_.curves.front().name,
                         "' cannot be used with ",
                         has_pol ? "a poloidal winding (static toroidal field)" : "a poloidal (port) pickup",
                         layer ? ": thin layers are not modelled in the toroidal-field problem yet"
                               : ": sheets are not modelled in the toroidal-field problem yet"),
                  "/curves", "Model the sheet or layer as a thin region (e.g. a frame or rectangle a few mm thick).");
    }
  }
  // thin magnetic layers (docs/physics/thin_magnetic_layer.md)
  std::vector<ThinLayer> layers;
  for (auto& c : d_.curves) {
    if (!c.thin_layer()) continue;
    ThinLayer L;
    L.name = c.name;
    L.attr = mb_.attr_of_curve.at(c.name);
    L.mu_r = d_.materials.at(c.material).mu_r;
    L.thickness = c.thickness;
    L.curve_index = static_cast<int>(&c - d_.curves.data());
    layers.push_back(L);
  }
  auto region_of_elem = [this, &sp](int e) { return region_name(sp.mesh.GetAttribute(e)); };
  if (!layers.empty()) {
    // A superconducting or conducting sheet drawn on the same path as a layer would tie both copies and
    // short the layer, whichever face the conductor really sits on.
    std::map<int, const spec::Curve*> curve_of_attr;
    for (auto& c : d_.curves) curve_of_attr[mb_.attr_of_curve.at(c.name)] = &c;
    std::map<int, std::vector<const spec::Curve*>> on_face;
    for (int be = 0; be < sp.mesh.GetNBE(); ++be) {
      auto it = curve_of_attr.find(sp.mesh.GetBdrAttribute(be));
      if (it != curve_of_attr.end()) on_face[checked_bdr_face(sp.mesh, be)].push_back(it->second);
    }
    for (auto& [f, cs] : on_face) {
      const spec::Curve* layer = nullptr;
      const spec::Curve* sheet = nullptr;
      for (auto* c : cs) (c->thin_layer() ? layer : sheet) = c;
      if (!layer || !sheet) continue;
      throw Error(strcat("the sheet '", sheet->name, "' and the thin magnetic layer '", layer->name,
                         "' share mesh faces (the sheet lies on the layer's path): the sheet would short the "
                         "layer, whichever face of the layer the conductor really sits on"),
                  strcat("/curves/", &*layer - d_.curves.data(), "/path"),
                  "Offset the sheet from the layer by about an element, or model the superconductor as a region "
                  "with the layer on its surface.");
    }
  }
  // per-layer report, with a warning where the mesh next to a layer is thinner than ~4 layer thicknesses
  auto layer_report = [&](const PoloidalProblem& p, const ASolution& s, const char* what) {
    json rep = p.thin_layer_report(s);
    const int warn_ratio = thin_layer_warn_ratio(sp.order);
    for (auto& L : rep) {
      const std::string nm = L["name"].get<std::string>();
      const double hr = L["min_h_perp_over_d"].get<double>();
      if (hr > 0 && hr < warn_ratio)
        warnings.push_back(strcat(what, ": the mesh next to thin layer '", nm, "' is only ", [hr] {
                                    char b[32];
                                    std::snprintf(b, sizeof b, "%.3g", hr);
                                    return std::string(b);
                                  }(),
                                  " layer thicknesses high (< ", warn_ratio, " at mesh order ", sp.order,
                                  "); the half-strip term can make the system indefinite there, and the model "
                                  "assumes the layer is thin compared with the resolved field"));
      // saturation: the model is linear (docs/physics/thin_magnetic_layer.md, validity condition 3)
      const spec::Material& mt = d_.materials.at(d_.find_curve(nm)->material);
      const bool given = mt.bh.B_sat > 0 && mt.kind == spec::MaterialKind::Linear && mt.bh.model == "given";
      const double Bsat = given ? mt.bh.B_sat : 0.7;
      const double Bl = L["B_layer_max_T"].get<double>();
      L["B_sat_T"] = Bsat;
      L["B_sat_source"] = given ? "material B_sat" : "default 0.7 T (mu-metal); give the material a B_sat";
      if (Bl > Bsat)
        warnings.push_back(strcat(what, ": thin layer '", nm, "' carries up to ", Bl, " T in the linear model, above ",
                                  given ? "its material's B_sat of " : "the default saturation threshold of ", Bsat,
                                  given ? " T" : " T (mu-metal; give the material a B_sat)",
                                  ": a real layer saturates there, and results that depend on its shielding are "
                                  "not reliable"));
    }
    return rep;
  };

  // ------------------------------------------------------------ static poloidal field
  json static_json;
  json bg_source_resolution;  // h |grad B| / |B| per region near an analytic background source
  if (has_az || has_sc_flux) {
    std::vector<int> body_of_elem;
    std::map<int, int> body_of_curve;
    auto bodies = find_bodies(sp, mb_, info, d_, false, body_of_elem, body_of_curve);
    std::vector<Master> masters;
    for (auto& b : bodies) {
      Master m;
      m.name = b.names.empty() ? "body" : b.names.front();
      const spec::Superconductor* st = sc_state(d_, b.names);
      spec::Constraint c = st ? st->azimuthal : spec::Constraint{};
      if (b.on_axis) {
        m.fixed = true;
        m.psi = 0;
        if (c.value != 0) warnings.push_back("superconductor '" + m.name + "' touches the axis; its flux is fixed to zero");
      } else if (c.kind == spec::Constraint::Kind::Flux) {
        m.fixed = true;
        m.psi = c.value / (2 * pi);
      } else {
        m.current = c.value;
      }
      masters.push_back(m);
    }
    std::vector<ARole> roles(ne);
    for (int e = 0; e < ne; ++e) {
      ARole& ro = roles[e];
      const ElemInfo& x = info[e];
      if (body_of_elem[e] >= 0) {
        ro.master = true;
        ro.master_id = body_of_elem[e];
        continue;
      }
      switch (x.mat->kind) {
        case spec::MaterialKind::Iron:
          ro.law = law_of_material.at(mat_name(e));
          ro.bh = ro.law->isotropic();
          ro.nu = 1.0 / (mu0 * x.mat->mu_r);
          break;
        case spec::MaterialKind::Linear: ro.nu = 1.0 / (mu0 * x.mat->mu_r); break;
        default: ro.nu = 1.0 / mu0; break;
      }
      if (x.winding && x.winding->type == spec::WindingType::Azimuthal) ro.J = winding_J(*x.winding);
      if (x.winding && !x.winding->circuit.empty()) ro.nu = 1.0 / mu0;  // keep coil regions explicit (not tied)
    }
    tie_enclosed_cavities(sp, roles, body_of_curve);
    a_lab_ = std::make_unique<PoloidalProblem>(sp, roles, masters, body_of_curve);
    if (!layers.empty()) a_lab_->set_thin_layers(layers, region_of_elem);
    if (bg_.active()) {
      // magnetic regions and thin layers respond to the background (scattered-field form); a nonlinear law is
      // evaluated at the total field
      a_lab_->set_background_field([this](double r, double z, double& br, double& bz) { bg_.B(r, z, br, bz); });
      a_lab_->set_background_flux([this](double r, double z) { return bg_.psi(r, z); });
      if (!bg_.legacy()) {
        const double c0[3] = {0.0, 0.0, mb_.domain_center_z};
        check_dipoles_outside(bg_, c0, mb_.domain_radius);
        bg_source_resolution = background_source_clearance(sp, info, bg_, d_, mb_.attr_of_curve);
      }
      const bool bg_law =
          std::any_of(roles.begin(), roles.end(), [](const ARole& r) { return !r.master && r.bh != nullptr; });
      // The critical-state analysis linearizes iron at mu_r and does not drive magnetic regions by a background, so
      // with a nonlinear law in a background it would disagree with the static solve (the parser refuses the linear
      // case for the same reason).
      if (bg_law && d_.hts.enabled) {
        std::vector<std::string> law_regions;
        for (int e = 0; e < ne; ++e)
          if (!roles[e].master && roles[e].bh &&
              std::find(law_regions.begin(), law_regions.end(), info[e].region) == law_regions.end())
            law_regions.push_back(info[e].region);
        throw Error(strcat("the critical-state ('hts') analysis is not available with a background field and a "
                           "nonlinear magnetic law (region", law_regions.size() > 1 ? "s " : " ",
                           quoted_list(law_regions), "): it linearizes iron at its mu_r and does not include a "
                           "background field's drive of magnetic regions, so it would disagree with the static solve, "
                           "which evaluates the law at the total field"),
                    "/hts",
                    "Give the background's magnet as windings instead of a 'background', or drop the 'hts' section "
                    "(the static solve then takes the background with the nonlinear law).",
                    model::codes::route_not_implemented);
      }
      // The edge of a grid inside magnetic material is a current sheet there (decided on the material, per element and
      // per face): refused when a region on the cut has a nonlinear law, a finding when they are all linear (which
      // solve as they did).
      const GridEdgeCheck edge = grid_edge_check(sp, info, roles, bg_, d_);
      {
        const std::vector<RegionCut>& cuts = edge.cut;
        std::vector<std::string> names, law_names;
        double b = 0;
        for (const RegionCut& c : cuts) {
          names.push_back(c.region);
          if (c.law) law_names.push_back(c.region);
          b = std::max(b, c.B_t);
        }
        const std::string sheet = strcat(" (largest ", b / mu0, " A/m: the tangential background ", b,
                                         " T at the cut over mu0; details per region)");
        const char* hint =
            "Extend the grid's r and z ranges to cover the magnetic material with a margin, or move it wholly inside "
            "or outside the grid (outside it the grid's field is zero).";
        if (!law_names.empty())
          throw Error(strcat("the edge of the background grid passes through magnetic material of the region",
                             names.size() > 1 ? "s " : " ", quoted_list(names), ", where ", quoted_list(law_names),
                             law_names.size() > 1 ? " have" : " has",
                             " a nonlinear magnetic law: the background jumps to zero at the edge, which inside "
                             "magnetic material acts as a current sheet", sheet),
                      "/background", hint, model::codes::background_grid_edge, cut_details(cuts).dump());
        if (!cuts.empty())
          spec::append_finding(
              d_, {spec::EmFinding::Kind::warning,
                   Error(strcat("the edge of the background grid passes through magnetic material of the region",
                                names.size() > 1 ? "s " : " ", quoted_list(names),
                                ": the background jumps to zero at the edge, which inside magnetic material acts as a "
                                "current sheet", sheet, ", and the field of the material includes it"),
                         "/background", hint, model::codes::background_grid_edge, cut_details(cuts).dump())});
        // magnetic material wholly outside the grid sees no background at all
        if (!edge.outside.empty()) {
          std::string which;
          for (size_t i = 0; i < edge.outside.size(); ++i)
            which += strcat(i == 0 ? "" : (i + 1 == edge.outside.size() ? " and " : ", "), "'", edge.outside[i], "' (",
                            edge.outside_all[i] ? "all of it" : "a part of it; the rest lies inside the grid", ")");
          spec::append_finding(
              d_, {spec::EmFinding::Kind::warning,
                   Error(strcat("magnetic material of the region", edge.outside.size() > 1 ? "s " : " ", which,
                                " lies wholly outside the background grid, where the grid's field is zero: that "
                                "material sees no background"),
                         "/background",
                         "Extend the grid's r and z ranges to cover the magnetic material if the background reaches "
                         "it.",
                         model::codes::background_magnetic_region_outside_grid,
                         json{{"regions", edge.outside}}.dump())});
        }
      }
      // A bilinear grid has kinks along its lines, so it is not curl-free: refused with a nonlinear law, a finding
      // with linear magnetic regions.
      if (d_.background.type == "grid" && d_.background.interpolation == "bilinear") {
        std::vector<std::string> mag;
        for (int e = 0; e < ne; ++e)
          if (responds_to_background(roles[e]) &&
              std::find(mag.begin(), mag.end(), info[e].region) == mag.end())
            mag.push_back(info[e].region);
        const std::string what =
            "a bilinear background grid (interpolation \"bilinear\") with magnetic material (" + quoted_list(mag) +
            "): the bilinear interpolant of B has kinks along the grid lines, so it is not curl-free, and inside "
            "magnetic material its curl acts as currents";
        const std::string hint =
            "Use \"interpolation\": \"hermite\" (the default: a bicubic flux function, whose B is divergence-free, "
            "consistent with the flux and without kinks; its curl is the interpolation error, which falls with the grid "
            "spacing).";
        const std::string details = json{{"regions", mag}}.dump();
        if (bg_law)
          throw Error(what + "; a nonlinear magnetic law needs a curl-free background", "/background/interpolation",
                      hint, model::codes::background_bilinear_grid, details);
        if (!mag.empty())
          spec::append_finding(d_, {spec::EmFinding::Kind::warning,
                                    Error(what + ", which the field of those regions includes",
                                          "/background/interpolation", hint, model::codes::background_bilinear_grid,
                                          details)});
      }
      std::vector<double> off(sp.ndof());
      bool outside = false;
      for (int i = 0; i < sp.ndof(); ++i) {
        off[i] = bg_.psi(sp.r[i], sp.z[i]);
      }
      for (int e = 0; e < ne; ++e) {
        if (!(roles[e].master || info[e].winding)) continue;
        for (int dd : sp.edofs(e)) if (!bg_.inside(sp.r[dd], sp.z[dd])) outside = true;
      }
      if (outside) warnings.push_back("parts of superconductors, cavities or windings lie outside the background field grid (taken as zero there)");
      a_lab_->set_tie_offset(off);
      // a design with neither a pickup nor windings (an eigenmode design) has no W_mag or cost; with a nonlinear law
      // there is no stored energy to exclude anything from (the finding static.energy_undefined says so)
      if ((d_.pickup || !d_.windings.empty()) && !bg_law)
        warnings.push_back("a background field is present: W_mag and cost exclude the background magnet");
    }
    std::vector<double> bg_link;  // background linkage of each persistent circuit
    for (auto cc : circuit_coils(false)) {
      bg_link.push_back(0.0);
      if (bg_.active()) {  // linkage of the background with the circuit
        double lam = 0;
        PointEval pe2;
        const RefTable& t2 = sp.table(sp.quad_rule());
        for (auto& part : cc.parts)
          for (int e : part.elements)
            for (int q = 0; q < t2.nq; ++q) {
              sp.eval(e, t2, q, pe2);
              lam += part.turns / part.area * 2 * pi * bg_.psi(pe2.r, pe2.z) * pe2.w;
            }
        cc.flux_linkage -= lam;
        bg_link.back() = lam;
      }
      a_lab_->add_circuit_coil(cc);
    }
    a_lab_->set_open_boundary(kOuterAttr, mb_.domain_radius, 80, mb_.domain_center_z);
    if (frozen_) {
      a_lab_sol_ = a_lab_->evaluate(frozen_y_lab_, frozen_ic_lab_);
    } else {
      log(1, "solving static poloidal field");
      const spec::StaticSolverSpec& ss = d_.solver.statics;
      const bool law = std::any_of(roles.begin(), roles.end(), [](const ARole& r) { return !r.master && r.bh; });
      PoloidalNewtonOptions no;
      no.newton_tol = 1e-10;
      no.max_newton = ss.max_iterations > 0 ? ss.max_iterations : axi_max_newton();
      no.rtol = ss.newton_rtol;
      no.initial_guess = ss.initial_guess.empty() ? "zero" : ss.initial_guess;
      no.automatic = ss.continuation_auto;
      no.factors = ss.factors;
      no.continuation_given = ss.continuation_given;
      // the Newton record (static.nonlinear) of every solve with a law; a line search that finds no step keeps the
      // iterate (line_search_collapsed)
      no.record = law;
      no.keep_no_step = true;
      no.region_of = [&info](int e) { return info[e].region; };
      a_lab_sol_ = a_lab_->solve(no, o.verbose);
      json& sd = a_lab_sol_.diagnostics;
      if (sd.contains("newton")) {
        json nl = sd["newton"];
        sd.erase("newton");
        for (const char* k : {"converged", "newton_iterations", "relative_residual"}) nl[k] = sd[k];
        if (nl.contains("reason")) newton_reason_ = nl["reason"].get<std::string>();
        if (const std::string fw = newton::fault_warning(); !fw.empty()) warnings.push_back(fw);
        static_state_factor_ = nl.value("state_factor", 1.0);
        if (nl.contains("continuation") && !nl["continuation"]["started_after"].is_null() && nl["converged"].get<bool>())
          warnings.push_back(strcat("nonlinear static solve: converged through continuation (",
                                    nl["continuation"]["steps"].size(),
                                    " Newton stages: the full drive hit the iteration cap, so the drive was raised in "
                                    "steps; static.nonlinear.continuation)"));
        static_json["nonlinear"] = std::move(nl);
        // the continuation of an object-form B-H law at the converged state (law_findings.hpp)
        report_law_use("poloidal", law_report::counts_from_record(static_json["nonlinear"].value("regions", json::object())),
                       &static_json["nonlinear"]);
      }
    }
    if (a_lab_sol_.diagnostics.contains("circuits")) {
      // report total linkages (the reduced problem carries the reaction field only)
      auto& cj = a_lab_sol_.diagnostics["circuits"];
      for (size_t c = 0; c < cj.size() && c < bg_link.size(); ++c) {
        if (bg_link[c] == 0.0) continue;
        cj[c]["flux_linkage_Wb"] = cj[c]["flux_linkage_Wb"].get<double>() + bg_link[c];
        cj[c]["target_Wb"] = cj[c]["target_Wb"].get<double>() + bg_link[c];
        cj[c]["background_linkage_Wb"] = bg_link[c];
      }
    }
    {
      const json& sd = a_lab_sol_.diagnostics;
      if (!sd.value("converged", true)) {
        warnings.push_back(strcat("static poloidal field: Newton did not converge in ", sd.value("newton_iterations", 0),
                                  " iterations (relative residual ", sd.value("relative_residual", 0.0),
                                  "); results are NOT reliable. Check B-H data, circuit targets and mesh.",
                                  mesh_note()));
      }
      for (auto& c : sd.value("circuits", json::array())) {
        double got = c["flux_linkage_Wb"], want = c["target_Wb"];
        // A zero-flux circuit achieves its target by cancelling large contributions, so judge the
        // residual against the scale of the linkage integral, not against the target (which is 0).
        double scale = std::max({std::fabs(want), std::fabs(got), c.value("linkage_scale_Wb", 0.0), 1e-12});
        if (std::fabs(got - want) > 1e-6 * scale)
          warnings.push_back(strcat("circuit '", c["name"].get<std::string>(), "': flux linkage ", got,
                                    " Wb differs from its target ", want, " Wb by ", got - want,
                                    " Wb, which is more than 1e-6 of the linkage scale ", scale, " Wb"));
      }
    }
    json bj = json::array();
    for (size_t b = 0; b < bodies.size(); ++b) {
      bj.push_back({{"names", bodies[b].names},
                    {"psi_Wb_per_rad", a_lab_sol_.psi[b]},
                    {"flux_Wb", 2 * pi * a_lab_sol_.psi[b]},
                    {"net_azimuthal_current_A", a_lab_sol_.current[b]},
                    {"constraint", masters[b].fixed ? "flux" : "net_current"}});
    }
    // effective current density of persistent-circuit windings (for forces and reports)
    coil_J_.assign(ne, 0.0);
    {
      auto ccs = circuit_coils(false);
      for (size_t c = 0; c < ccs.size(); ++c)
        for (auto& part : ccs[c].parts)
          for (int e : part.elements) coil_J_[e] = part.turns * a_lab_sol_.coil_current[c] / part.area;
    }
    static_json["poloidal"] = {{"energy_J", a_lab_sol_.energy},
                               {"energy_quadratic_J", a_lab_sol_.energy_quadratic},
                               {"bodies", bj},
                               {"solver", a_lab_sol_.diagnostics}};
    // the force potential with a background (whatever the laws); the co-energy without one, when magnetic material
    // takes part (docs/design_format.md, "Energies and forces with magnetic materials")
    if (!bg_source_resolution.is_null()) static_json["poloidal"]["background_source_resolution"] = bg_source_resolution;
    if (a_lab_sol_.has_interaction_potential) {
      static_json["poloidal"]["interaction_potential_J"] = a_lab_sol_.interaction_potential;
      static_json["poloidal"]["interaction_potential_parts"] = {
          {"exterior_J", a_lab_sol_.ip_exterior},
          {"exterior_radius_m", mb_.domain_radius},
          {"superconductors_J", a_lab_sol_.ip_superconductors},
          {"windings_background_J", a_lab_sol_.ip_windings_background}};
    }
    if (!bg_.active() && magnetic_regions) static_json["poloidal"]["coenergy_J"] = a_lab_sol_.coenergy;
    if (!a_lab_sol_.energy_defined) {
      // A background field with a nonlinear law: the stored energy is not defined (null, present). The reaction
      // field's secant quadratic form 0.5 int nu(|B_tot|) |B[u]|^2 is reported under its own name; it is no energy.
      energy_undefined_ = true;
      static_json["poloidal"]["energy_J"] = nullptr;
      static_json["poloidal"]["reaction_secant_form_J"] = a_lab_sol_.energy_quadratic;
      spec::append_finding(
          d_, {spec::EmFinding::Kind::warning,
               Error(std::string(kEnergyUndefined) +
                         ": static.poloidal.energy_J, coupling.W_mag_J, coupling.g_factor and the benchmarks' "
                         "W_mag_at_req_J and cost are null",
                     "/background",
                     "static.poloidal.reaction_secant_form_J reports the reaction field's secant quadratic form, "
                     "(1/2) int nu(|B_bg + B|) |B|^2 dV with B the reaction field, which is not an energy; the "
                     "potential of the interaction with the background, whose derivatives are the forces, is "
                     "static.poloidal.interaction_potential_J. Psi, L_p, the fields and the amplitude scaling are "
                     "reported as for any design with nonlinear iron.",
                     model::codes::static_energy_undefined)});
      BackgroundChecks checks = background_checks(sp, info, a_lab_->roles(), bg_, d_,
                                                  [this](int e, const PointEval& pe, double& Br, double& Bz) {
                                                    double A = 0;
                                                    static_poloidal(e, pe, Br, Bz, A);
                                                  });
      static_json["poloidal"]["background_checks"] = checks.values;
      for (spec::EmFinding& f : checks.findings) spec::append_finding(d_, std::move(f));
    }
    if (!layers.empty()) static_json["poloidal"]["thin_layers"] = layer_report(*a_lab_, a_lab_sol_, "static field");
  }

  // A poloidal solve that ended with law_not_finite may have written a state where a law is not finite (the drive's
  // first iterate already beyond the law's finite range). The problems linearized about that state (the pickup's RF
  // problems and their small-signal models, the windings' incremental inductances, the toroidal problems' permeability)
  // then take the iron's initial permeability, as the toroidal path and the 3D engine do. The test is
  // PoloidalProblem::law_finite_at's (H, dH/dB and w at every quadrature point of the law elements), at the total field
  // of the written state, where those problems evaluate the law.
  if (a_lab_ && newton_reason_ == "law_not_finite") {
    const RefTable& tq = sp.table(sp.quad_rule());
    PointEval pq;
    for (int e = 0; e < ne && poloidal_law_finite_; ++e) {
      const ARole& ro = a_lab_->roles()[e];
      if (ro.master || !ro.bh) continue;
      for (int q = 0; q < tq.nq && poloidal_law_finite_; ++q) {
        sp.eval(e, tq, q, pq);
        double Br, Bz, A;
        static_poloidal(e, pq, Br, Bz, A);
        const double b = std::sqrt(Br * Br + Bz * Bz);
        if (!std::isfinite(ro.bh->H(b)) || !std::isfinite(ro.bh->dHdB(b)) || !std::isfinite(ro.bh->energy(b)))
          poloidal_law_finite_ = false;
      }
    }
    if (!poloidal_law_finite_)
      log(2, "  the law is not finite at the written state: the problems about that state take the initial permeability");
  }

  // ------------------------------------------------------------ static toroidal field
  // secant permeability of iron at the static field (for linearized problems)
  // (at the total field: with a background, the reduced solution plus the background; without one, the solution)
  auto mu_secant = [this](int e, const PointEval& pe) -> double {
    const ARole& ro = a_lab_->roles()[e];
    if (!ro.bh) return 1.0 / ro.nu;
    double Br, Bz, A;
    static_poloidal(e, pe, Br, Bz, A);
    return 1.0 / ro.bh->nu(std::sqrt(Br * Br + Bz * Bz));
  };
  auto mu_static = [&](int e) -> double { return mu_static_of(info[e]); };  // constant per element fallback
  const bool iron_nonlinear_static = a_lab_ && std::any_of(a_lab_->roles().begin(), a_lab_->roles().end(),
                                                          [](const ARole& r) { return r.bh != nullptr; });
  // the problems about the static state follow the poloidal field's law only where it is finite there
  const bool pol_state = iron_nonlinear_static && poloidal_law_finite_;
  bool iron_both_fields = false;  // nonlinear iron in both the poloidal and the toroidal static field (approximated)

  if (has_pol) {
    std::vector<HRole> roles(ne);
    std::vector<Profile> profiles;
    std::map<std::string, int> prof_of;
    for (auto& w : d_.windings) {
      if (w.type != spec::WindingType::Poloidal) continue;
      Profile p;
      p.name = w.name;
      p.kind = Profile::Kind::Winding;
      p.current = w.ampere_turns;
      prof_of[w.region] = static_cast<int>(profiles.size());
      profiles.push_back(p);
    }
    for (int e = 0; e < ne; ++e) {
      HRole& ro = roles[e];
      const ElemInfo& x = info[e];
      ro.mu = mu_static(e);
      if (pol_state && x.mat->kind == spec::MaterialKind::Iron) ro.mu_at = mu_secant;
      if (is_sc(x)) ro.kind = HKind::Excluded;
      else if (x.winding && prof_of.count(x.region)) {
        ro.kind = HKind::Profile;
        ro.profile = prof_of[x.region];
      }
    }
    auto cons = [this](const std::vector<std::string>& names) {
      const spec::Superconductor* st = sc_state(d_, names);
      return st ? st->poloidal : spec::Constraint{};
    };
    h_lab_ = std::make_unique<ToroidalProblem>(sp, mb_, roles, profiles, cons);
    log(1, "solving static toroidal field");
    h_lab_sol_ = h_lab_->solve(o.verbose);
    // Nonlinear iron in the static toroidal field. Iron is current-free, so H = G/r there with G fixed
    // by the linked currents; B = B_BH(H) pointwise. Only flux-constrained holes couple G to mu, which a
    // secant fixed point resolves (one confirming pass otherwise).
    std::vector<int> iron_el;
    double dWc = 0;  // the co-energy's correction relative to the energy (iron in the toroidal field)
    for (int e = 0; e < ne; ++e)
      if (roles[e].kind == HKind::Level && info[e].mat->kind == spec::MaterialKind::Iron) iron_el.push_back(e);
    double gmax = 0;
    for (int e : iron_el) gmax = std::max(gmax, std::fabs(h_lab_sol_.G_elem[e]));
    if (gmax > 0) {
      if (iron_nonlinear_static) {
        iron_both_fields = true;
        warnings.push_back("iron carries both poloidal and toroidal static fields: its permeability follows the "
                           "poloidal field only (approximation)");
      } else {
        int it = 0;
        double change = 1;
        const int max_passes = d_.solver.statics.max_iterations > 0 ? d_.solver.statics.max_iterations : 30;
        const RefTable& tq = sp.table(sp.quad_rule());
        // The law at the iron's quadrature points of a toroidal solution: B = B_of_H(H) and H(B) finite at every point
        // (B_of_H gives NaN where no finite B has H(B) = H). Checked before each pass, so that the iteration never
        // assembles a problem from a law that is not finite there; the count of the points that fail.
        auto points_not_finite = [&](const std::vector<double>& G) {
          long bad = 0;
          PointEval pq;
          for (int e : iron_el) {
            const BHLaw* law = bh_of.at(mat_name(e));
            for (int q = 0; q < tq.nq; ++q) {
              sp.eval(e, tq, q, pq);
              if (pq.r <= 0) continue;
              const double B = law->B_of_H(std::fabs(G[e]) / pq.r);
              if (!std::isfinite(B) || !std::isfinite(law->H(B))) ++bad;
            }
          }
          return bad;
        };
        long not_finite = 0;  // quadrature points where the law is not finite at the last pass's field
        for (; it < max_passes && change > 1e-12; ++it) {
          not_finite = points_not_finite(h_lab_sol_.G_elem);
          if (not_finite > 0) break;
          // One shared copy of the element G values for all iron elements. Capturing the vector by value in
          // each element's closure cost (iron elements) x (all elements) x 8 bytes: 287 GB for a toroid whose
          // field box is filled with iron (117k of 306k elements), and every copy of `roles` duplicated it again.
          const auto Gp = std::make_shared<const std::vector<double>>(h_lab_sol_.G_elem);
          const std::vector<double>& G = *Gp;
          for (int e : iron_el) {
            const BHLaw* law = bh_of.at(mat_name(e));
            roles[e].mu_at = [Gp, law](int ee, const PointEval& pe) {
              const double H = pe.r > 0 ? std::fabs((*Gp)[ee]) / pe.r : 0.0;
              return H > 0 ? law->B_of_H(H) / H : 1.0 / law->nu0();
            };
          }
          std::unique_ptr<ToroidalProblem> last_problem = std::move(h_lab_);
          HSolution last = std::move(h_lab_sol_);
          h_lab_ = std::make_unique<ToroidalProblem>(sp, mb_, roles, profiles, cons);
          h_lab_sol_ = h_lab_->solve(o.verbose);
          // the largest change of G; a change that is not a number makes it not a number (std::max would drop it)
          change = 0;
          bool nan_change = false;
          for (int e : iron_el) {
            const double c = std::fabs(h_lab_sol_.G_elem[e] - G[e]) / gmax;
            if (std::isnan(c)) nan_change = true;
            else change = std::max(change, c);
          }
          if (nan_change) {  // the results stay those of the last finite pass
            h_lab_ = std::move(last_problem);
            h_lab_sol_ = std::move(last);
            change = std::numeric_limits<double>::quiet_NaN();
            break;
          }
        }
        const bool law_failed = not_finite > 0 || std::isnan(change);
        if (!law_failed && change > 1e-12)
          warnings.push_back(strcat("static toroidal field: the iron secant iteration did not converge (change ", change,
                                    ").", mesh_note()));
        // stored energy int H.dB in iron (the linear solve counts 1/2 B H); every value it uses must be finite
        double dW = 0;
        bool energy_finite = true;
        PointEval pe;
        std::map<std::string, law_report::RegionCount> beyond;  // object laws only: quadrature points past the data end
        for (int e : iron_el) {
          if (law_failed) break;
          const BHLaw* law = bh_of.at(mat_name(e));
          const bool object_law = d_.materials.at(mat_name(e)).bh.object;
          for (int q = 0; q < tq.nq; ++q) {
            sp.eval(e, tq, q, pe);
            if (pe.r <= 0) continue;
            const double H = std::fabs(h_lab_sol_.G_elem[e]) / pe.r, B = law->B_of_H(H);
            if (object_law && B > law->range().B_max_T) {
              law_report::RegionCount& c = beyond[info[e].region];
              c.region = info[e].region;
              ++c.points;
              c.B_max_T = std::max(c.B_max_T, B);
            }
            const double w = law->energy(B);
            if (!std::isfinite(B) || !std::isfinite(w)) energy_finite = false;
            dW += pe.w * pe.r * (w - 0.5 * B * H);
            dWc += pe.w * pe.r * (0.5 * B * H - w);  // co-energy B H - w in place of B H / 2
          }
        }
        const bool not_finite_law = law_failed || !energy_finite;
        if (!not_finite_law) h_lab_sol_.energy += 2 * pi * dW;
        // relative to the corrected energy; at a pass where the law is not finite the results are the last finite
        // pass's, whose energy is the secant problem's quadratic form, and so is its co-energy
        dWc = not_finite_law ? 0.0 : dWc - dW;
        h_lab_sol_.diagnostics["iron_secant_iterations"] = it;
        // a nonlinear static solve: its outcome is recorded
        h_lab_sol_.diagnostics["converged"] = !not_finite_law && !(change > 1e-12);
        if (not_finite_law) {
          h_lab_sol_.diagnostics["reason"] = "law_not_finite";
          if (not_finite > 0) h_lab_sol_.diagnostics["law_not_finite_points"] = not_finite;
          warnings.push_back(strcat(
              "static toroidal field: the B-H law of the iron is not finite at the iron's field (no finite B with H(B) = H, "
              "or a value of H or of the energy that is not finite",
              not_finite > 0 ? strcat(", at ", not_finite, " quadrature points") : std::string(),
              "): the secant iteration stopped after ", it, " passes and the results are those of the last pass at which "
              "the law was finite; the RF problems use the initial permeability."));
          // a law that is not finite decides the status, whatever the poloidal solve found at its end
          if (newton_reason_.empty() || newton_reason_ == "law_out_of_range" || newton_reason_ == "iteration_cap") {
            newton_reason_ = "law_not_finite";
            law_lead_.clear();
          }
        } else if (change > 1e-12) {
          h_lab_sol_.diagnostics["reason"] = "iteration_cap";
          // a toroidal pass that did not converge decides the status, whatever the poloidal solve found at its end
          if (newton_reason_.empty() || newton_reason_ == "law_out_of_range") {
            newton_reason_ = "iteration_cap";
            law_lead_.clear();
          }
        }
        if (!beyond.empty()) {
          std::vector<law_report::RegionCount> counts;
          for (auto& kv : beyond) counts.push_back(kv.second);
          report_law_use("toroidal", counts, &h_lab_sol_.diagnostics);
        }
        iron_toroidal_ = !not_finite_law;  // the RF closures evaluate the law at a state where it is finite
      }
    }
    static_json["toroidal"] = {{"energy_J", h_lab_sol_.energy}, {"solver", h_lab_sol_.diagnostics}};
    if (!bg_.active() && magnetic_regions) static_json["toroidal"]["coenergy_J"] = h_lab_sol_.energy + 2 * pi * dWc;
  }
  // (electrostatics-only designs need no magnet: electrostatics_analysis, cpp/src/axi_electro.cpp)
  AXMP_REQUIRE(a_lab_ || h_lab_ || d_.electrostatics.enabled,
              "the design has no magnet: add a winding with nonzero ampere_turns", "/windings",
              "A design with only an 'electrostatics' section needs no magnet.");
  // Secant permeability of iron at the static field, used by the RF pickup problems. Exact for RF fields
  // perpendicular to the static field (all built-in template topologies); parallel components would need the
  // differential permeability.
  std::function<double(int, const PointEval&)>& mu_rf_iron = mu_rf_iron_;
  mu_rf_iron = nullptr;
  if (pol_state) {
    mu_rf_iron = mu_secant;
  } else if (iron_toroidal_) {
    // Shared, not captured by value: this closure is copied into the role of every iron element of the
    // pickup problems and, through iron_mu(), of the full-wave TE/TM problems (alpha_at, beta_at), so
    // per-element vectors captured by value would cost (iron elements) x (all elements).
    const auto G = std::make_shared<const std::vector<double>>(h_lab_sol_.G_elem);
    auto law_vec = std::make_shared<std::vector<const BHLaw*>>(ne, nullptr);  // stored problems outlive locals
    for (int e = 0; e < ne; ++e)
      if (info[e].mat->kind == spec::MaterialKind::Iron) (*law_vec)[e] = bh_of.at(mat_name(e));
    const std::shared_ptr<const std::vector<const BHLaw*>> law_of = law_vec;
    mu_rf_iron = [G, law_of](int e, const PointEval& pe) {
      const BHLaw* law = (*law_of)[e];
      const double H = pe.r > 0 ? std::fabs((*G)[e]) / pe.r : 0.0;
      return H > 0 ? law->B_of_H(H) / H : 1.0 / law->nu0();
    };
  }
  // Small-signal models of object-form laws in the pickup problems (bh.small_signal; small_signal.hpp). Legacy string
  // laws keep mu_rf_iron (the secant) in every pickup problem. An object law follows its model through the orientation
  // of its static field: over a poloidal static field the azimuthal pickup's (poloidal) signal sees the full 2x2
  // tensor and the port pickup's (toroidal) signal, transverse to it, the secant; over a toroidal static field the port
  // pickup's signal, parallel to it, sees dB/dH and the azimuthal pickup's, transverse, the secant; iron without a static
  // field has its initial permeability (reversible data: their value at B = 0). "secant" is the legacy expression.
  const bool object_laws = std::any_of(info.begin(), info.end(), [](const ElemInfo& x) {
    return x.mat && small_signal::object_law(*x.mat);
  });
  auto object_model = [&](int e) -> const spec::Material* {  // the element's object law with a model other than secant
    const spec::Material* m = info[e].mat;
    return small_signal::object_law(*m) && small_signal::model_of(*m) != small_signal::Model::secant ? m : nullptr;
  };
  // the static |B| of iron in the static toroidal field, where H = |G|/r and B = B(H) of the law
  std::shared_ptr<const std::vector<double>> G_toroidal;
  if (iron_toroidal_ && object_laws) G_toroidal = std::make_shared<const std::vector<double>>(h_lab_sol_.G_elem);
  auto B_toroidal = [G_toroidal](const BHLaw* law, int e, const PointEval& pe) {
    const double H = pe.r > 0 ? std::fabs((*G_toroidal)[e]) / pe.r : 0.0;
    return H > 0 ? law->B_of_H(H) : 0.0;
  };
  // azimuthal pickup: the role of an object-law element (its legacy role is set already)
  auto azimuthal_small_signal = [&](int e, ARole& ro) {
    const spec::Material* m = object_model(e);
    if (!m) return;
    const BHLaw* law = bh_of.at(mat_name(e));
    const bool reversible = small_signal::model_of(*m) == small_signal::Model::reversible;
    if (pol_state && a_lab_->roles()[e].bh) {  // poloidal static field: the tensor
      ro.K_at = [this, m, law](int ee, const PointEval& pp, double* K) {
        double Br, Bz, A;
        static_poloidal(ee, pp, Br, Bz, A);
        small_signal::tensor_2d(*m, *law, Br, Bz, K);
      };
    } else if (reversible && iron_toroidal_) {  // toroidal static field: the data across it
      ro.nu_at = [m, law, B_toroidal](int ee, const PointEval& pp) {
        return 1.0 / small_signal::mu_scalar(*m, *law, B_toroidal(law, ee, pp), false);
      };
    } else if (reversible && !pol_state && !iron_toroidal_) {  // no static field (or a law not finite at it)
      ro.nu = 1.0 / small_signal::mu_scalar(*m, *law, 0.0, false);
    }
  };
  // port pickup: the role of an object-law element
  auto port_small_signal = [&](int e, HRole& ro) {
    const spec::Material* m = object_model(e);
    if (!m) return;
    const BHLaw* law = bh_of.at(mat_name(e));
    const bool reversible = small_signal::model_of(*m) == small_signal::Model::reversible;
    if (pol_state) {  // poloidal static field, transverse to the signal: the secant, or the data across it
      if (reversible && a_lab_->roles()[e].bh)
        ro.mu_at = [this, m, law](int ee, const PointEval& pp) {
          double Br, Bz, A;
          static_poloidal(ee, pp, Br, Bz, A);
          return small_signal::mu_scalar(*m, *law, std::sqrt(Br * Br + Bz * Bz), false);
        };
    } else if (iron_toroidal_) {  // toroidal static field, parallel to the signal: dB/dH, or the data along it
      ro.mu_at = [m, law, B_toroidal](int ee, const PointEval& pp) {
        return small_signal::mu_scalar(*m, *law, B_toroidal(law, ee, pp), true);
      };
    } else if (reversible) {  // no static field
      ro.mu = small_signal::mu_scalar(*m, *law, 0.0, true);
    }
  };

  // ------------------------------------------------------------ pickup mode
  json pick_json;
  if (d_.pickup) {
    const auto& pk = *d_.pickup;
    if (pk.kind == spec::Pickup::Kind::Azimuthal) {
      std::vector<int> body_of_elem;
      std::map<int, int> body_of_curve;
      auto bodies = find_bodies(sp, mb_, info, d_, true, body_of_elem, body_of_curve);
      int pb = -1;
      std::vector<Master> masters;
      for (size_t b = 0; b < bodies.size(); ++b) {
        Master m;
        m.name = bodies[b].names.empty() ? "body" : bodies[b].names.front();
        bool is_pick = std::find(bodies[b].names.begin(), bodies[b].names.end(), pk.conductor) != bodies[b].names.end();
        const spec::Superconductor* st = sc_state(d_, bodies[b].names);
        bool slit = st && st->azimuthal_slit;
        if (bodies[b].on_axis) {
          AXMP_REQUIRE(!is_pick, "the pickup conductor touches the symmetry axis and cannot carry azimuthal current",
                      "/pickup/conductor");
          m.fixed = true;
          m.psi = 0;
        } else if (is_pick) {
          m.current = I_pick_;
          pb = static_cast<int>(b);
        } else if (slit) {
          m.current = 0;
        } else {
          m.fixed = true;  // RF fluxoid conservation
          m.psi = 0;
        }
        masters.push_back(m);
      }
      AXMP_REQUIRE(pb >= 0, "pickup conductor '" + pk.conductor + "' not found among conductors", "/pickup/conductor");
      {
        // A conductor in several pieces would carry the readout current in each piece, and L_p from the
        // energy and from the flux would disagree (with or without thin magnetic layers).
        int n_pick = 0;
        for (auto& b : bodies)
          if (std::find(b.names.begin(), b.names.end(), pk.conductor) != b.names.end()) ++n_pick;
        AXMP_REQUIRE(n_pick == 1,
                    strcat("pickup conductor '", pk.conductor, "' forms ", n_pick, " separate superconducting bodies"),
                    "/pickup/conductor",
                    "The readout current needs one connected conductor: join the pieces (a thin magnetic layer does "
                    "not separate one region), or name one piece as its own region.");
      }
      std::vector<ARole> roles(ne);
      for (int e = 0; e < ne; ++e) {
        ARole& ro = roles[e];
        if (body_of_elem[e] >= 0) {
          ro.master = true;
          ro.master_id = body_of_elem[e];
          continue;
        }
        const auto* m = info[e].mat;
        ro.nu = 1.0 / mu_static(e);
        if (m->kind == spec::MaterialKind::Iron && mu_rf_iron) {
          ro.nu_at = [mu_rf_iron](int ee, const PointEval& pp) { return 1.0 / mu_rf_iron(ee, pp); };
        }
        if (object_laws) azimuthal_small_signal(e, ro);
      }
      tie_enclosed_cavities(sp, roles, body_of_curve);
      a_pick_ = std::make_unique<PoloidalProblem>(sp, roles, masters, body_of_curve);
      if (!layers.empty()) a_pick_->set_thin_layers(layers, region_of_elem);
      for (auto& cc : circuit_coils(true)) a_pick_->add_circuit_coil(cc);
      a_pick_->set_open_boundary(kOuterAttr, mb_.domain_radius, 80, mb_.domain_center_z);
      if (frozen_) {
        a_pick_sol_ = a_pick_->evaluate(frozen_y_pick_, frozen_ic_pick_);
      } else {
        log(1, "solving pickup mode (azimuthal readout current)");
        a_pick_sol_ = a_pick_->solve(o.verbose);
      }
      double L_flux = 2 * pi * a_pick_sol_.psi[pb] / I_pick_;
      double L_energy = 2 * a_pick_sol_.energy / (I_pick_ * I_pick_);
      pick_json = {{"kind", "azimuthal"},
                   {"conductor", pk.conductor},
                   {"current_A", I_pick_},
                   {"L_p_H", L_energy},
                   {"L_p_from_flux_H", L_flux},
                   {"energy_J", a_pick_sol_.energy},
                   {"solver", a_pick_sol_.diagnostics}};
      if (!layers.empty()) {
        pick_json["thin_layers"] = layer_report(*a_pick_, a_pick_sol_, "pickup mode");
        warnings.push_back("pickup mode: thin magnetic layers are treated as non-conducting (a ferrite-like layer); "
                           "a metal shield is a conductor at the readout frequency and screens instead "
                           "(docs/physics/thin_magnetic_layer.md, validity condition 3)");
      }
    } else {
      std::vector<HRole> roles(ne);
      Profile p;
      p.name = pk.port;
      p.kind = Profile::Kind::Port;
      p.current = I_pick_;
      if (pk.inside_point) {
        p.has_inside_point = true;
        p.inside_r = pk.inside_point->r;
        p.inside_z = pk.inside_point->z;
      }
      for (int e = 0; e < ne; ++e) {
        HRole& ro = roles[e];
        const ElemInfo& x = info[e];
        ro.mu = mu_static(e);
        if (mu_rf_iron && x.mat->kind == spec::MaterialKind::Iron) ro.mu_at = mu_rf_iron;
        if (object_laws) port_small_signal(e, ro);
        if (is_sc(x) || is_cond(x)) ro.kind = HKind::Excluded;
        else if (x.port) {
          ro.kind = HKind::Profile;
          ro.profile = 0;
        }
      }
      auto cons = [](const std::vector<std::string>&) {
        spec::Constraint c;
        c.kind = spec::Constraint::Kind::Flux;  // RF fluxoid conservation
        c.value = 0;
        return c;
      };
      h_pick_ = std::make_unique<ToroidalProblem>(sp, mb_, roles, std::vector<Profile>{p}, cons);
      log(1, "solving pickup mode (poloidal readout current)");
      h_pick_sol_ = h_pick_->solve(o.verbose);
      pick_json = {{"kind", "poloidal"},
                   {"port", pk.port},
                   {"current_A", I_pick_},
                   {"L_p_H", 2 * h_pick_sol_.energy / (I_pick_ * I_pick_)},
                   {"energy_J", h_pick_sol_.energy},
                   {"solver", h_pick_sol_.diagnostics}};
    }
  }
  // the object-law materials of the mesh and their regions (sorted)
  std::map<std::string, std::set<std::string>> object_regions;
  if (object_laws)
    for (int e = 0; e < ne; ++e)
      if (small_signal::object_law(*info[e].mat)) object_regions[mat_name(e)].insert(info[e].region);
  // the largest static |B| of each object-law material over the quadrature points of its elements (the total field of
  // the poloidal static problem, or B(H) of the toroidal one; 0 without a static field in the iron)
  std::map<std::string, double> object_bias;
  if (object_laws) {
    const RefTable& tb = sp.table(sp.quad_rule());
    PointEval pe;
    for (int e = 0; e < ne; ++e) {
      if (!small_signal::object_law(*info[e].mat)) continue;
      double& bmax = object_bias[mat_name(e)];
      const bool pol = iron_nonlinear_static && a_lab_->roles()[e].bh;
      if (!pol && !(iron_toroidal_ && G_toroidal)) continue;
      const BHLaw* law = bh_of.at(mat_name(e));
      for (int q = 0; q < tb.nq; ++q) {
        sp.eval(e, tb, q, pe);
        double b;
        if (pol) {
          double Br, Bz, A;
          static_poloidal(e, pe, Br, Bz, A);
          b = std::sqrt(Br * Br + Bz * Bz);
        } else {
          b = B_toroidal(law, e, pe);
        }
        bmax = std::max(bmax, b);
      }
    }
  }
  // ------------------------------------------------------------ small-signal model of each object law: report, findings
  if (d_.pickup && object_laws) {
    json ss = json::object();
    for (const auto& [name, regs] : object_regions) {
      const spec::Material& m = d_.materials.at(name);
      const double bias = object_bias[name];
      const std::vector<std::string> rv(regs.begin(), regs.end());
      ss[name] = {{"model", m.bh.small_signal_model}, {"source", m.bh.small_signal_given ? "given" : "default"},
                  {"max_bias_T", bias}};
      for (const spec::EmFinding& f : small_signal::findings(m, name, rv, bias, ss[name])) {
        warnings.push_back(coded_warning(f));
        spec::append_finding(d_, spec::EmFinding(f));
      }
    }
    pick_json["small_signal"] = ss;
  }
  // ------------------------------------------------------------ inductances of a design with an object-form law
  // Per turn squared, for the current-driven windings in design order (a winding of a persistent circuit is not one:
  // its current follows its linkage). incremental[i][j] = d(flux per turn of i) / d(ampere-turns of j) about the static
  // state: the static model linearized (whatever the pickup's small-signal model) with the static constraints held
  // (fixed fluxes and net currents of superconductors, persistent linkages; the background fixed), one solve per
  // winding with a unit ampere-turn. Azimuthal and poloidal windings drive the poloidal and the toroidal problem, which
  // the static model decouples, and each incremental problem follows its own: the tangent of a law in the poloidal
  // static field (iron in a toroidal static field only has its initial permeability there, as in the static poloidal
  // solve), dB/dH in the toroidal one (or the poloidal field's secant where iron follows that). Their mutual terms are
  // zero, null where iron carries both static fields. apparent[i] = flux per turn of i over its ampere-turns where it
  // is the only source of its linkage (null otherwise, with the reason). The flux per turn of an azimuthal winding is the mean of 2 pi r A_phi over its section (as
  // windings.<name>.flux_per_turn_Wb); of a poloidal winding 2 pi int B_phi G_turns dr dz, with G_turns the toroidal
  // problem's G of its unit current when every superconductor carries no net poloidal current (the fraction of its
  // turns that encircle a point, over 2 pi).
  if (object_laws && !frozen_ && !o.minimal_post) {
    std::vector<const spec::Winding*> ws;
    std::vector<double> at;  // ampere-turns
    for (const spec::Winding& w : d_.windings) {
      const spec::Circuit* c = w.circuit.empty() ? nullptr : circuit_of(w.circuit);
      if (c && c->kind == spec::Circuit::Kind::Persistent) continue;
      if (w.type != spec::WindingType::Azimuthal && w.type != spec::WindingType::Poloidal) continue;
      ws.push_back(&w);
      at.push_back(c ? w.turns * c->current : w.ampere_turns);
    }
    const int nw = static_cast<int>(ws.size());
    if (nw > 0) {
      log(1, strcat("inductances of the windings (", nw, " incremental solves)"));
      std::vector<std::vector<double>> Linc(nw, std::vector<double>(nw, 0.0));
      std::vector<double> phi(nw, 0.0);  // static flux per turn
      auto index_of = [&](const spec::Winding* w) {
        for (int k = 0; k < nw; ++k)
          if (ws[k] == w) return k;
        return -1;
      };
      const RefTable& tq = sp.table(sp.quad_rule());
      // azimuthal windings: the mean of 2 pi r A over the section, A from `A_at` (the windings output's quadrature)
      auto az_flux = [&](const std::function<double(int, const PointEval&)>& A_at, std::vector<double>& out) {
        std::vector<double> num(nw, 0.0), den(nw, 0.0);
        PointEval pe;
        for (int e = 0; e < ne; ++e) {
          const spec::Winding* w = info[e].winding;
          const int k = w && w->type == spec::WindingType::Azimuthal ? index_of(w) : -1;
          if (k < 0) continue;
          for (int q = 0; q < tq.nq; ++q) {
            sp.eval(e, tq, q, pe);
            num[k] += 2 * pi * pe.r * A_at(e, pe) * pe.w;
            den[k] += pe.w;
          }
        }
        for (int k = 0; k < nw; ++k)
          if (den[k] > 0) out[k] = num[k] / den[k];
      };
      bool any_az = false, any_pol = false;
      for (const spec::Winding* w : ws) (w->type == spec::WindingType::Azimuthal ? any_az : any_pol) = true;
      if (any_az) {
        if (a_lab_)
          az_flux([this](int e, const PointEval& pe) {
                    double Br, Bz, A;
                    static_poloidal(e, pe, Br, Bz, A);
                    return A;
                  },
                  phi);
        std::vector<int> body_of_elem;
        std::map<int, int> body_of_curve;
        auto bodies = find_bodies(sp, mb_, info, d_, false, body_of_elem, body_of_curve);
        std::vector<Master> masters;
        for (auto& b : bodies) {  // the static constraints, held: fixed fluxes stay, prescribed currents stay
          Master m;
          m.name = b.names.empty() ? "body" : b.names.front();
          const spec::Superconductor* st = sc_state(d_, b.names);
          const spec::Constraint c = st ? st->azimuthal : spec::Constraint{};
          m.fixed = b.on_axis || c.kind == spec::Constraint::Kind::Flux;
          masters.push_back(m);
        }
        for (int j = 0; j < nw; ++j) {
          if (ws[j]->type != spec::WindingType::Azimuthal) continue;
          std::vector<ARole> roles(ne);
          for (int e = 0; e < ne; ++e) {
            ARole& ro = roles[e];
            const ElemInfo& x = info[e];
            if (body_of_elem[e] >= 0) {
              ro.master = true;
              ro.master_id = body_of_elem[e];
              continue;
            }
            ro.nu = x.mat->kind == spec::MaterialKind::Iron || x.mat->kind == spec::MaterialKind::Linear
                        ? 1.0 / (mu0 * x.mat->mu_r)
                        : 1.0 / mu0;
            // the static Newton tangent nu I + 2 dnu/dB^2 B B^T at B_tot (where the law is finite there)
            if (a_lab_ && poloidal_law_finite_ && a_lab_->roles()[e].bh) {
              const BHLaw* law = a_lab_->roles()[e].bh;
              ro.nu_at = [this, law](int ee, const PointEval& pp) {  // marks the element field-dependent
                double Br, Bz, A;
                static_poloidal(ee, pp, Br, Bz, A);
                return law->nu(std::sqrt(Br * Br + Bz * Bz));
              };
              ro.K_at = [this, law](int ee, const PointEval& pp, double* K) {
                double Br, Bz, A;
                static_poloidal(ee, pp, Br, Bz, A);
                const double b = std::sqrt(Br * Br + Bz * Bz), nu = law->nu(b), d2 = 2.0 * law->dnu_dB2(b);
                K[0] = nu + d2 * Br * Br;
                K[1] = d2 * Br * Bz;
                K[2] = nu + d2 * Bz * Bz;
              };
            }
            if (x.winding == ws[j]) ro.J = 1.0 / area[x.region];
            if (x.winding && !x.winding->circuit.empty()) ro.nu = 1.0 / mu0;  // coil regions explicit, as the static
          }
          tie_enclosed_cavities(sp, roles, body_of_curve);
          PoloidalProblem P(sp, roles, masters, body_of_curve);
          if (!layers.empty()) P.set_thin_layers(layers, region_of_elem);
          for (auto& cc : circuit_coils(true)) P.add_circuit_coil(cc);  // persistent linkages held
          P.set_open_boundary(kOuterAttr, mb_.domain_radius, 80, mb_.domain_center_z);
          const ASolution s = P.solve(o.verbose);
          std::vector<double> col(nw, 0.0);
          az_flux(
              [&P, &s](int e, const PointEval& pe) {
                double Br, Bz, A = 0;
                P.field(s, e, pe, Br, Bz, &A);
                return A;
              },
              col);
          for (int i = 0; i < nw; ++i)
            if (ws[i]->type == spec::WindingType::Azimuthal) Linc[i][j] = col[i];
        }
      }
      if (any_pol) {
        std::vector<HRole> roles(ne);
        std::vector<Profile> profiles;
        std::map<std::string, int> prof_of;
        for (const spec::Winding& w : d_.windings) {
          if (w.type != spec::WindingType::Poloidal) continue;
          Profile p;
          p.name = w.name;
          p.kind = Profile::Kind::Winding;
          prof_of[w.region] = static_cast<int>(profiles.size());
          profiles.push_back(p);
        }
        std::shared_ptr<const std::vector<double>> Gs;
        if (iron_toroidal_) Gs = std::make_shared<const std::vector<double>>(h_lab_sol_.G_elem);
        for (int e = 0; e < ne; ++e) {
          HRole& ro = roles[e];
          const ElemInfo& x = info[e];
          ro.mu = mu_static(e);
          if (x.mat->kind == spec::MaterialKind::Iron) {
            if (iron_toroidal_) {  // along the toroidal static field: dB/dH at H = |G|/r
              const BHLaw* law = bh_of.at(mat_name(e));
              ro.mu_at = [Gs, law](int ee, const PointEval& pp) {
                const double H = pp.r > 0 ? std::fabs((*Gs)[ee]) / pp.r : 0.0;
                return 1.0 / law->dHdB(H > 0 ? law->B_of_H(H) : 0.0);
              };
            } else if (pol_state) {  // the static model's toroidal permeability: the poloidal field's secant
              ro.mu_at = mu_secant;
            }
          }
          if (is_sc(x)) ro.kind = HKind::Excluded;
          else if (x.winding && prof_of.count(x.region)) {
            ro.kind = HKind::Profile;
            ro.profile = prof_of[x.region];
          }
        }
        auto held = [this](const std::vector<std::string>& names) {  // the static constraint, its value held
          const spec::Superconductor* st = sc_state(d_, names);
          spec::Constraint c = st ? st->poloidal : spec::Constraint{};
          c.value = 0;
          return c;
        };
        auto no_current = [](const std::vector<std::string>&) { return spec::Constraint{}; };
        std::vector<std::unique_ptr<ToroidalProblem>> inc(nw), turns(nw);
        std::vector<HSolution> inc_s(nw), turns_s(nw);
        for (int j = 0; j < nw; ++j) {
          if (ws[j]->type != spec::WindingType::Poloidal) continue;
          std::vector<Profile> pj = profiles;
          for (Profile& p : pj) p.current = p.name == ws[j]->name ? 1.0 : 0.0;
          inc[j] = std::make_unique<ToroidalProblem>(sp, mb_, roles, pj, held);
          inc_s[j] = inc[j]->solve(o.verbose);
          turns[j] = std::make_unique<ToroidalProblem>(sp, mb_, roles, pj, no_current);
          turns_s[j] = turns[j]->solve(o.verbose);
        }
        PointEval pe;
        for (int e = 0; e < ne; ++e)
          for (int q = 0; q < tq.nq; ++q) {
            sp.eval(e, tq, q, pe);
            double H, mu, Bs = 0;
            if (h_lab_) {
              h_lab_->field(h_lab_sol_, e, pe, H, mu);
              Bs = mu * H;
            }
            for (int i = 0; i < nw; ++i) {
              if (!turns[i]) continue;
              turns[i]->field(turns_s[i], e, pe, H, mu);
              const double G = H * pe.r;  // the turn fraction over 2 pi
              if (G == 0.0) continue;
              phi[i] += 2 * pi * Bs * G * pe.w;
              for (int j = 0; j < nw; ++j) {
                if (!inc[j]) continue;
                inc[j]->field(inc_s[j], e, pe, H, mu);
                Linc[i][j] += 2 * pi * mu * H * G * pe.w;
              }
            }
          }
      }
      // nonlinear iron in both static fields: the static model follows the poloidal field only, so the toroidal flux
      // depends on the azimuthal currents through the secant, which the decoupled incremental problems leave out
      json incremental = Linc;
      if (iron_both_fields)
        for (int i = 0; i < nw; ++i)
          for (int j = 0; j < nw; ++j)
            if (ws[i]->type != ws[j]->type) incremental[i][j] = nullptr;
      // the apparent inductance: flux per turn over ampere-turns where the winding is the only source of its linkage
      std::string none_reason;  // a reason that nulls every entry
      if (bg_.active()) none_reason = "a background field: the linkage is not zero at zero winding current";
      for (const spec::Superconductor& sc : d_.superconductors)
        if (none_reason.empty() && (sc.azimuthal.value != 0.0 || sc.poloidal.value != 0.0))
          none_reason = "the superconductor '" + sc.body + "' has trapped flux or a net current: the linkage is not zero "
                        "at zero winding current";
      for (const spec::Circuit& c : d_.circuits)
        if (none_reason.empty() && c.kind == spec::Circuit::Kind::Persistent && c.flux_linkage != 0.0)
          none_reason = "the persistent circuit '" + c.name + "' holds a linkage: the linkage is not zero at zero winding "
                        "current";
      if (none_reason.empty() && !newton_reason_.empty() && newton_reason_ != "law_out_of_range")
        none_reason = "the static solve did not converge (" + newton_reason_ + "): its state is not the design's";
      json apparent = nullptr, reasons = json::array();
      bool any_null = false;
      if (none_reason.empty()) {
        apparent = json::array();
        for (int k = 0; k < nw; ++k) {
          std::string why;
          if (at[k] == 0.0) why = "the winding carries no current";
          for (int j = 0; j < nw && why.empty(); ++j)
            if (j != k && at[j] != 0.0)
              why = "the winding '" + ws[j]->name + "' carries current too: the flux per turn holds the mutual terms";
          apparent.push_back(why.empty() ? json(phi[k] / at[k]) : json(nullptr));
          reasons.push_back(why.empty() ? json(nullptr) : json(why));
          any_null = any_null || !why.empty();
        }
      }
      std::vector<std::string> names;
      for (const spec::Winding* w : ws) names.push_back(w->name);
      json ind = {
          {"windings", names},
          {"incremental_H_per_turn2", incremental},
          {"apparent_H_per_turn2", apparent},
          {"note", "per turn squared, L_ij / (N_i N_j): incremental = d(flux per turn of i) / d(ampere-turns of j) about "
                   "the static state, from the tangent of the static model; apparent = flux per turn over ampere-turns, "
                   "where the winding is the only source of its linkage"}};
      if (!none_reason.empty()) ind["apparent_null_reason"] = none_reason;
      if (any_null) ind["apparent_null_reasons"] = reasons;
      if (iron_both_fields)
        ind["incremental_null_reason"] = "iron carries both poloidal and toroidal static fields: the static model follows "
                                         "the poloidal field only, so the mutual terms between azimuthal and poloidal "
                                         "windings are not defined";
      static_json["inductance"] = ind;
    }
  }
  results_ = json::object();
  results_["static"] = static_json;
  results_["pickup"] = pick_json;
  results_["warnings"] = warnings;
  solved_ = true;
  post(o);
  // The sensitivities are of the magnetoquasistatic figures of merit, so a sensitivity evaluation
  // skips the analyses that each cost solves of their own.
  if (!frozen_ && !o.minimal_post) {
    mechanics_thermal(o);  // linear elasticity and steady conduction (cpp/src/model_mech.cpp)
    fullwave_analysis(o);
    hts_analysis(o);
    electrostatics_analysis(o);  // electrostatics (cpp/src/axi_electro.cpp)
  } else {
    drop_mechanics();  // this solve has none: an earlier one is not this solve's
  }
  results_["timing"]["solve_s"] = timer.seconds();
  // A design that uses the background with a nonlinear law carries each finding in `warnings` too, as
  // "<code>: <message>"; for every other design the findings are in `findings` only.
  if (energy_undefined_)
    for (const spec::EmFinding& f : d_.findings) {
      const json line = coded_warning(f);  // a finding already written as a warning (the law's) is not written twice
      const json& w = results_["warnings"];
      if (std::find(w.begin(), w.end(), line) == w.end()) results_["warnings"].push_back(line);
    }
  spec::write_findings(results_, d_.findings);  // the design's findings (none: no key)
} catch (const SolverFailure& failure) {
  if (!mb_.mesh) throw;
  std::string note;
  try {
    note = mesh_note(true);
  } catch (const std::exception& e) {  // the original failure must survive a failing check
    note = strcat(" (The mesh check failed: ", e.what(), ")");
  }
  throw with_hint_note(failure, note);
}

AxiModel::Sample AxiModel::eval(int e, const mfem::IntegrationPoint& ip) const {
  PointEval pe;
  sp_->eval_at(e, ip, pe);
  return eval_pe(e, pe);
}

void AxiModel::static_poloidal(int e, const PointEval& pe, double& Br, double& Bz, double& A) const {
  a_lab_->field(a_lab_sol_, e, pe, Br, Bz, &A);
  if (bg_.active() && !a_lab_->roles()[e].master) {  // master elements already hold the total flux
    // the background at the written state's drive factor (1 unless a static nonlinear solve did not converge)
    const double f = static_state_factor_;
    double br, bz;
    bg_.B(pe.r, pe.z, br, bz);
    Br += f * br;
    Bz += f * bz;
    if (pe.r > 0) A += f * bg_.psi(pe.r, pe.z) / pe.r;
  }
}

int AxiModel::fw_bias(int e, const PointEval& pe, double& Br, double& Bz, double& Bphi) const {
  Br = Bz = Bphi = 0.0;
  // at a poloidal state where the law is not finite (law_not_finite), no bias: the data at B = 0, as the pickup's
  if (a_lab_ && poloidal_law_finite_ && a_lab_->roles()[e].bh) {
    double A = 0.0;
    static_poloidal(e, pe, Br, Bz, A);
    return 1;
  }
  if (iron_toroidal_ && h_lab_) {
    double H = 0.0, mu = 0.0;
    h_lab_->field(h_lab_sol_, e, pe, H, mu);  // iron's mu here is the law's secant B(H)/H
    Bphi = std::fabs(mu * H);
    return 2;
  }
  return 0;
}

AxiModel::Sample AxiModel::eval_pe(int e, const PointEval& pe) const {
  Sample s;
  s.region = sp_->mesh.GetAttribute(e);
  if (a_lab_) {
    static_poloidal(e, pe, s.Br, s.Bz, s.A);
    s.psi = pe.r * s.A;
  }
  if (h_lab_) {
    double H, mu;
    h_lab_->field(h_lab_sol_, e, pe, H, mu);
    s.Bphi = mu * H;
  }
  if (a_pick_) {
    double A = 0;
    a_pick_->field(a_pick_sol_, e, pe, s.pBr, s.pBz, &A);
    s.pBr /= I_pick_;
    s.pBz /= I_pick_;
    s.ppsi = pe.r * A / I_pick_;
  }
  if (h_pick_) {
    double H, mu;
    h_pick_->field(h_pick_sol_, e, pe, H, mu);
    s.pBphi = mu * H / I_pick_;
  }
  return s;
}

bool AxiModel::magnetic_element(int e) const {
  const spec::Region* g = d_.find_region(region_name(sp_->mesh.GetAttribute(e)));
  if (!g) return false;
  const spec::Material& mt = d_.materials.at(g->material);
  return mt.kind == spec::MaterialKind::Iron || (mt.kind == spec::MaterialKind::Linear && mt.mu_r != 1.0);
}

const BHLaw* AxiModel::magnetic_law(int e) const {
  const spec::Region* g = d_.find_region(region_name(sp_->mesh.GetAttribute(e)));
  if (!g || d_.materials.at(g->material).kind != spec::MaterialKind::Iron) return nullptr;
  auto it = bh_of_material_.find(g->material);
  return it == bh_of_material_.end() ? nullptr : it->second;
}

// The law's secant for iron whichever static problem carries its field (the poloidal one evaluates the law at B; the
// toroidal one through H = G/r and B(H), so B_phi of a sample is the law's B and nu(|B|) its H), 1/(mu0 mu_r) for a
// linear material.
double AxiModel::secant_nu(int e, double B) const {
  const spec::Region* g = d_.find_region(region_name(sp_->mesh.GetAttribute(e)));
  if (!g) return 1.0 / mu0;
  const spec::Material& mt = d_.materials.at(g->material);
  if (const BHLaw* law = magnetic_law(e)) return law->nu(B);
  if (mt.kind == spec::MaterialKind::Iron || mt.kind == spec::MaterialKind::Linear) return 1.0 / (mu0 * mt.mu_r);
  return 1.0 / mu0;
}

AxiModel::MagneticTraction AxiModel::magnetic_face_traction(int body_elem, int other_elem,
                                                            mfem::FaceElementTransformations& FT, double nr,
                                                            double nz) const {
  MagneticTraction t;
  const mfem::IntegrationPoint& ipo = FT.Elem1No == other_elem ? FT.GetElement1IntPoint() : FT.GetElement2IntPoint();
  const Sample so = eval(other_elem, ipo);
  const spec::Region* go = d_.find_region(region_name(sp_->mesh.GetAttribute(other_elem)));
  const bool sc = go && d_.materials.at(go->material).kind == spec::MaterialKind::Superconductor;
  t.kind = magnetic_element(other_elem) ? 1 : sc ? 2 : 0;
  // (r, z, phi): the azimuthal component is tangential
  const double n[3] = {nr, nz, 0.0}, Bo[3] = {so.Br, so.Bz, so.Bphi};
  double Bb[3] = {0.0, 0.0, 0.0}, nub = 0, nuo = 0;
  if (t.kind != 0) {
    const mfem::IntegrationPoint& ipb = FT.Elem1No == body_elem ? FT.GetElement1IntPoint() : FT.GetElement2IntPoint();
    const Sample sb = eval(body_elem, ipb);
    Bb[0] = sb.Br, Bb[1] = sb.Bz, Bb[2] = sb.Bphi;
    nub = secant_nu(body_elem, magnetic::norm3(Bb));
    if (t.kind == 1) nuo = secant_nu(other_elem, magnetic::norm3(Bo));
  }
  const magnetic::FaceTraction f = magnetic::face_traction(t.kind, Bb, Bo, nub, nuo, n);
  t.tr = f.t[0];
  t.tz = f.t[1];
  t.tr_b = f.t_b[0], t.tz_b = f.t_b[1], t.tr_o = f.t_o[0], t.tz_o = f.t_o[1];
  t.Ht_jump2 = f.Ht_jump2;
  t.Hg2 = f.Hg2;
  return t;
}

std::vector<AxiModel::Sample> AxiModel::sample(const std::vector<double>& r, const std::vector<double>& z) const {
  AXMP_REQUIRE(solved_, "solve the model before sampling");
  AXMP_REQUIRE(r.size() == z.size(), "r and z must have the same length");
  const int n = static_cast<int>(r.size());
  mfem::DenseMatrix pts(2, n);
  for (int i = 0; i < n; ++i) {
    pts(0, i) = r[i];
    pts(1, i) = z[i];
  }
  mfem::Array<int> eid;
  mfem::Array<mfem::IntegrationPoint> ips;
  sp_->mesh.FindPoints(pts, eid, ips, false);
  std::vector<Sample> out(n);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (int i = 0; i < n; ++i) {
    if (eid[i] < 0) {
      out[i].Br = out[i].Bz = out[i].Bphi = out[i].psi = out[i].A = nan;
      out[i].pBr = out[i].pBz = out[i].pBphi = nan;
      continue;
    }
    out[i] = eval(eid[i], ips[i]);
  }
  return out;
}

// ---------------------------------------------------------------- post-processing
void AxiModel::post(const SolveOptions& o) {
  Timer timer;
  const Space& sp = *sp_;
  const mfem::Mesh& m = sp.mesh;
  const int ne = m.GetNE();
  json& R = results_;
  json checks = json::array();
  json& warnings = R["warnings"];

  // ------------------------------------------------------------ coupling Psi
  double Psi = 0;
  const RefTable& tab = sp.table(sp.quad_rule());
  bool psi_excluded = false;  // background terms with "psi": false stay out of Psi
  for (int k = 0; k < bg_.n_terms(); ++k) psi_excluded = psi_excluded || !bg_.psi_enabled(k);
  if (a_pick_ || h_pick_) {
#pragma omp parallel reduction(+ : Psi)
    {
      PointEval pe;
#pragma omp for schedule(dynamic, 256)
      for (int e = 0; e < ne; ++e) {
        for (int q = 0; q < tab.nq; ++q) {
          sp.eval(e, tab, q, pe);
          double val = 0;
          if (a_lab_ && h_pick_) {
            double Br, Bz, A, H, mu;
            static_poloidal(e, pe, Br, Bz, A);
            if (psi_excluded && !a_lab_->roles()[e].master && pe.r > 0)
              A -= static_state_factor_ * (bg_.psi(pe.r, pe.z) - bg_.psi_in_flux(pe.r, pe.z)) / pe.r;
            h_pick_->field(h_pick_sol_, e, pe, H, mu);
            val += A * mu * H;
          }
          if (h_lab_ && a_pick_) {
            double Br, Bz, A, H, mu;
            a_pick_->field(a_pick_sol_, e, pe, Br, Bz, &A);
            h_lab_->field(h_lab_sol_, e, pe, H, mu);
            val += A * mu * H;
          }
          Psi += pe.w * pe.r * val;
        }
      }
    }
    Psi *= 2 * pi / I_pick_;
  }

  // ------------------------------------------------------------ energy, inductance, F
  double W = 0;
  if (a_lab_) W += a_lab_sol_.energy;
  if (h_lab_) W += h_lab_sol_.energy;
  // with a background and a nonlinear law the stored energy is not defined: W, g, the energy and cost at the
  // requirement are null (present), never 0
  const bool energy_undefined = energy_undefined_;
  // note: R["pickup"] on a non-const json would INSERT a null member for a design with no
  // pickup, which later breaks the scene summary; look it up without creating it
  const json* pickup_json = R.contains("pickup") && R["pickup"].is_object() ? &R["pickup"] : nullptr;
  double Lp = pickup_json && pickup_json->contains("L_p_H") ? (*pickup_json)["L_p_H"].get<double>() : 0.0;
  if (a_pick_) {
    double Lf = R["pickup"]["L_p_from_flux_H"];
    checks.push_back({{"name", "pickup inductance: flux vs energy"},
                      {"relative_difference", std::fabs(Lf - Lp) / std::max(Lp, 1e-300)}});
  }
  if (a_lab_) {
    const json& sd = a_lab_sol_.diagnostics;
    checks.push_back({{"name", "static poloidal solve"},
                      {"converged", sd.value("converged", true)},
                      {"newton_iterations", sd.value("newton_iterations", 0)},
                      {"relative_residual", sd.value("relative_residual", 0.0)}});
    for (auto& c : sd.value("circuits", json::array())) {
      double got = c["flux_linkage_Wb"], want = c["target_Wb"];
      const double sc = std::max({std::fabs(want), std::fabs(got), c.value("linkage_scale_Wb", 0.0), 1e-12});
      checks.push_back({{"name", "circuit flux linkage: " + c["name"].get<std::string>()},
                        {"achieved_Wb", got}, {"target_Wb", want}, {"difference_Wb", got - want},
                        {"linkage_scale_Wb", c.value("linkage_scale_Wb", 0.0)},
                        {"relative", (got - want) / sc}});
    }
  }
  // device extent and cold envelope
  double rmax = 0, zmin = 1e300, zmax = -1e300, crmax = 0, czmin = 1e300, czmax = -1e300;
  for (auto& g : d_.regions) {
    double a, b, c, e;
    g.shape.bbox(a, b, c, e);
    rmax = std::max(rmax, b);
    zmin = std::min(zmin, c);
    zmax = std::max(zmax, e);
    const auto& mat = d_.materials.at(g.material);
    bool wind = std::any_of(d_.windings.begin(), d_.windings.end(), [&](auto& w) { return w.region == g.name; });
    bool cold = !mat.warm && (wind || mat.kind != spec::MaterialKind::Vacuum);
    if (cold) {
      crmax = std::max(crmax, b);
      czmin = std::min(czmin, c);
      czmax = std::max(czmax, e);
    }
  }
  for (auto& c : d_.curves) {
    double a, b, cc, e;
    c.path.bbox(a, b, cc, e);
    rmax = std::max(rmax, b);
    zmin = std::min(zmin, cc);
    zmax = std::max(zmax, e);
    if (d_.materials.at(c.material).warm) continue;  // e.g. a warm thin mu-metal shield: not in the cold envelope
    crmax = std::max(crmax, b);
    czmin = std::min(czmin, cc);
    czmax = std::max(czmax, e);
  }
  const double A_cold = crmax > 0 ? 2 * pi * crmax * (crmax + (czmax - czmin)) : 0.0;
  double iron_kg = 0;
  for (int e = 0; e < ne; ++e) {
    const spec::Region* g = d_.find_region(region_name(m.GetAttribute(e)));
    if (!g) continue;
    const auto& mat = d_.materials.at(g->material);
    if (mat.kind != spec::MaterialKind::Iron) continue;
    PointEval pe;
    for (int q = 0; q < tab.nq; ++q) {
      sp.eval(e, tab, q, pe);
      iron_kg += mat.density * 2 * pi * pe.r * pe.w;
    }
  }

  const double F = (Lp > 0) ? std::pow(Psi, 4) / (Lp * Lp) : 0.0;
  json coupling = {{"Psi_SI_H_T_m2", Psi},
                   {"Psi_natural_T_m3", Psi / mu0},
                   {"L_p_H", Lp},
                   {"L_p_natural_m", Lp / mu0},
                   {"F_SI_T4_H2_m8", F},
                   {"F_natural_T4_m10", F / (mu0 * mu0)},
                   {"W_mag_J", W},
                   {"device_radius_m", rmax},
                   {"device_height_m", zmax - zmin},
                   {"g_factor", (Lp > 0 && W > 0) ? Psi * Psi / (Lp * W * rmax * rmax) / (mu0 * mu0) : 0.0},
                   {"note", "g = Psi^2/(L_p W R^2) in natural units, R = device outer radius"}};
  // the stored energy not defined (a background with a law), or not finite (a law not finite at a law_not_finite state):
  // so is g
  if (energy_undefined || !std::isfinite(W)) {
    coupling["W_mag_J"] = nullptr;
    coupling["g_factor"] = nullptr;
  }
  R["coupling"] = coupling;
  R["geometry"] = {{"A_cold_m2", A_cold},
                   {"cold_envelope", {{"r_max_m", crmax}, {"z_min_m", czmin}, {"z_max_m", czmax}}},
                   {"iron_mass_kg", iron_kg}};

  // ------------------------------------------------------------ peak fields, forces, losses
  std::map<std::string, double> peak_region, sc_peak, sc_peak_regular;
  double peak_all = 0;
  if (!o.minimal_post) post_fields(o, Lp, checks, peak_region, peak_all, sc_peak, sc_peak_regular);

  // ------------------------------------------------------------ requirements, scaling, cost
  json bench = json::array();
  const json conductor_data = R.contains("_conductor_data") ? R["_conductor_data"] : json::object();
  const bool has_conductors = !conductor_data.empty();
  auto conductor_margins = [&](double fscale, double cscale, double lscale = 1.0) {
    json out = json::object();
    for (auto& [name, op] : conductor_data.items()) {
      const auto& c = d_.conductors.at(op["conductor"].get<std::string>());
      auto law = make_jc(c);
      const json* worst = nullptr;
      double frac = -1, jc_w = 0;
      for (auto& p : op["points"]) {
        const double J = cscale * p["J_engineering_A_m2"].get<double>() / c.fill_factor;
        const double jc = law->Jc(fscale * p["Bperp_T"].get<double>(), fscale * p["Bpar_T"].get<double>(), c.T_op);
        const double f = jc > 0 ? J / jc : (J > 0 ? 1e30 : 0.0);
        if (f > frac || (f == frac && worst && p["B_T"].get<double>() > (*worst)["B_T"].get<double>())) {
          frac = f;
          jc_w = jc;
          worst = &p;
        }
      }
      AXMP_REQUIRE(worst != nullptr, "winding '" + name + "' has no field evaluation points");
      const double J = cscale * (*worst)["J_engineering_A_m2"].get<double>() / c.fill_factor;
      const double Bp = fscale * (*worst)["Bperp_T"].get<double>();
      const double Bt = fscale * (*worst)["Bpar_T"].get<double>();
      const double ss = load_line_scale(*law, Bp, Bt, J, c.T_op);
      json j = {{"conductor", op["conductor"]},
                {"law", law->law()},
                {"T_op_K", c.T_op},
                {"fill_factor", c.fill_factor},
                {"area_m2", lscale * lscale * op["area_m2"].get<double>()},
                {"ampere_turns_A", cscale * lscale * lscale * op["ampere_turns_A"].get<double>()},
                {"J_engineering_A_m2", cscale * (*worst)["J_engineering_A_m2"].get<double>()},
                {"J_engineering_mean_A_m2", cscale * op["J_engineering_integral_A"].get<double>() /
                                                  op["area_m2"].get<double>()},
                {"J_superconductor_A_m2", J},
                {"B_peak_T", fscale * op["B_peak_T"].get<double>()},
                {"B_peak_location", {{"r_m", lscale * op["B_peak_r_m"].get<double>()},
                                       {"z_m", lscale * op["B_peak_z_m"].get<double>()}}},
                {"worst_point", {{"r_m", lscale * (*worst)["r_m"].get<double>()},
                                   {"z_m", lscale * (*worst)["z_m"].get<double>()},
                                   {"B_T", fscale * (*worst)["B_T"].get<double>()},
                                   {"B_perp_T", Bp},
                                   {"B_par_T", Bt},
                                   {"field_angle_to_tape_deg", std::atan2(Bp, Bt) * 180 / pi}}},
                {"Jc_A_m2", jc_w},
                {"load_line_fraction", frac},
                {"short_sample", {{"scale", ss}, {"J_superconductor_A_m2", ss * J},
                                   {"B_T", ss * fscale * (*worst)["B_T"].get<double>()}}},
                {"ok", frac <= 1.0}};
      if (law->temperature_dependent()) {
        const double Tcs = current_sharing_T(*law, Bp, Bt, J, c.T_op);
        j["current_sharing_T_K"] = Tcs;
        j["temperature_margin_K"] = Tcs - c.T_op;
      } else {
        j["temperature_margin"] = "not available: this conductor's Jc does not depend on temperature "
                                    "(a field-only fit or table); give the temperature dependence to get a margin";
      }
      if (jc_w <= 0)
        j["status"] = "the field at the worst point is above the critical surface of this conductor "
                       "(Jc = 0): load_line_fraction is reported as 1e30";
      if (op["poloidal"].get<bool>())
        j["current_note"] =
            "poloidal winding: the current density is J = grad(G)/r (uniform-resistivity distribution) and "
            "varies over the cross-section; J_engineering_A_m2 is its value at the worst point and "
            "J_engineering_mean_A_m2 the area average. At a sharp inner corner of the winding path J is "
            "singular and the peak grows under mesh refinement, as the superconductor surface field does; "
            "round the corner (shape fillet) or read J_engineering_mean_A_m2, which does not";
      if (law->anisotropic())
        j["note"] = "anisotropic conductor: B_perp is the component normal to the tape plane "
                     "(conductors.tape_normal); the worst point is the point of largest J/Jc on the winding";
      out[name] = std::move(j);
    }
    return out;
  };
  auto load_line_worst = [&](double fscale, double cscale) {
    double worst = 0;
    for (auto& [name, op] : conductor_data.items()) {
      const auto& c = d_.conductors.at(op["conductor"].get<std::string>());
      auto law = make_jc(c);
      for (auto& p : op["points"]) {
        const double J = cscale * p["J_engineering_A_m2"].get<double>() / c.fill_factor;
        const double jc = law->Jc(fscale * p["Bperp_T"].get<double>(), fscale * p["Bpar_T"].get<double>(), c.T_op);
        worst = std::max(worst, jc > 0 ? J / jc : (J > 0 ? 1e30 : 0.0));
      }
    }
    return worst;
  };
  const bool linear = !(a_lab_ && std::any_of(a_lab_->roles().begin(), a_lab_->roles().end(),
                                               [](const ARole& r) { return r.bh != nullptr; })) &&
                      !iron_toroidal_;
  // field limits for the cost options: superconductor wall (regular peak, i.e. away from sharp corners)
  // and winding peak
  double sc_wall = 0, wind_peak = 0;
  for (auto& [k, v] : sc_peak_regular) sc_wall = std::max(sc_wall, v);
  for (auto& w : d_.windings)
    if (peak_region.count(w.region)) wind_peak = std::max(wind_peak, peak_region[w.region]);
  const double sc_cap = d_.cost.sc_wall_cap, b_cap = d_.cost.B_peak_cap;
  const double ll_cap = d_.cost.load_line_cap;
  auto caps_json = [&](double scale, double cscale) {
    json j = json::object();
    double viol = 0;
    if (sc_cap > 0) {
      j["sc_wall_T"] = scale * sc_wall;
      j["sc_wall_cap_T"] = sc_cap;
      viol = std::max(viol, scale * sc_wall / sc_cap - 1);
    }
    if (b_cap > 0) {
      j["winding_peak_T"] = scale * wind_peak;
      j["B_peak_cap_T"] = b_cap;
      viol = std::max(viol, scale * wind_peak / b_cap - 1);
    }
    if (has_conductors && ll_cap > 0) {
      const double frac = load_line_worst(scale, cscale);
      j["load_line_fraction"] = frac;
      j["load_line_cap"] = ll_cap;
      viol = std::max(viol, frac / ll_cap - 1);
    }
    if (sc_cap > 0 || b_cap > 0 || (has_conductors && ll_cap > 0)) {
      j["violation"] = std::max(viol, 0.0);  // max(field/cap - 1, 0)
      j["ok"] = viol <= 0;
    }
    return j;
  };
  // amplitude scaling is exact only for linear problems with no fixed (non-scaling) sources
  const bool fixed_sources =
      std::any_of(d_.superconductors.begin(), d_.superconductors.end(),
                  [](auto& sc) { return sc.azimuthal.value != 0.0 || sc.poloidal.value != 0.0; }) ||
      std::any_of(d_.circuits.begin(), d_.circuits.end(), [](auto& c) { return c.flux_linkage != 0.0; }) ||
      bg_.active();
  for (auto& b : d_.benchmarks) {
    scan::Requirement req = scan::F_required(b, d_.scan);
    json bj = {{"name", b.name}, {"Q", b.Q}, {"T_K", b.T}, {"eta_A", b.eta_A},
               {"F_req_SI", req.F_SI}, {"F_req_natural_T4_m10", req.F_nat}, {"g_min_GeV", req.g_min_GeV}};
    if (F > 0) {
      double s = std::pow(req.F_SI / F, 0.25);
      double Wr = s * s * W;
      bj["amplitude_scale"] = s;
      bj["F_over_F_req"] = F / req.F_SI;
      bj["W_mag_at_req_J"] = Wr;
      if (energy_undefined) bj["W_mag_at_req_J"] = nullptr;
      bj["B_max_at_req_T"] = s * peak_all;
      json scp = json::object(), scr = json::object();
      for (auto& [k, v] : sc_peak) scp[k] = s * v;
      for (auto& [k, v] : sc_peak_regular) scr[k] = s * v;
      bj["superconductor_surface_at_req_T"] = scp;
      bj["superconductor_surface_regular_at_req_T"] = scr;
      if (sc_cap > 0 || b_cap > 0 || (has_conductors && ll_cap > 0)) bj["caps_at_req"] = caps_json(s, s);
      if (has_conductors) bj["conductor_margins"] = conductor_margins(s, s);
      if (energy_undefined) {
        // the cost model is a function of the stored energy at the requirement
        bj["cost"] = nullptr;
        bj["cost_note"] = strcat("not defined (", model::codes::static_energy_undefined,
                                 "): the cost model needs the stored magnetic energy at the requirement, which a design "
                                 "with a background field and a nonlinear magnetic law does not have");
      } else {
        auto c = cost::evaluate(d_.cost, Wr, A_cold, iron_kg);
        bj["cost"] = c.to_json();
      }
      if (iron_kg == 0 && !energy_undefined) {
        double l = cost::optimal_scale(d_.cost, Wr, A_cold);
        auto copt = cost::evaluate(d_.cost, Wr / (l * l), A_cold * l * l, 0);
        const double fs = s * std::pow(l, -2.5);  // field scale at the cost-optimal size
        json sco = json::object();
        for (auto& [k, v] : sc_peak_regular) sco[k] = fs * v;
        bj["cost_optimal_size"] = {{"length_scale", l},
                                   {"device_radius_m", rmax * l},
                                   {"B_max_T", fs * peak_all},
                                   {"superconductor_surface_regular_T", sco},
                                   {"W_mag_J", Wr / (l * l)},
                                   {"cost", copt.to_json()}};
        if (sc_cap > 0 || b_cap > 0 || (has_conductors && ll_cap > 0))
          bj["cost_optimal_size"]["caps"] = caps_json(fs, fs / l);
        if (has_conductors) bj["cost_optimal_size"]["conductor_margins"] = conductor_margins(fs, fs / l, l);
      }
      if (!linear && energy_undefined) {
        bj["note"] = "iron is nonlinear and a background field does not scale with the winding currents: amplitude "
                     "scaling is a first estimate; rescale the sources and re-solve";
      } else if (!linear) {
        bj["note"] = "iron is nonlinear: amplitude scaling is a first estimate; rescale the sources and re-solve";
      } else if (fixed_sources) {
        bj["note"] = "fixed fluxes, prescribed superconductor currents, persistent-circuit linkages or a background "
                     "field do not scale with the winding currents: amplitude scaling is approximate";
      }
    }
    bench.push_back(bj);
  }
  R["benchmarks"] = bench;
  R["checks"] = checks;
  R["linear"] = linear;
  R["mesh"] = {{"elements", ne}, {"order", sp.order}, {"dofs", sp.ndof()}, {"info", mb_.info}};
  R["design"] = {{"name", d_.name}, {"parameters", d_.parameters}};
  R["version"] = kVersion;
  R["timing"]["post_s"] = timer.seconds();
  R.erase("_conductor_data");
  (void)o;
  (void)warnings;
}

// Peak fields, forces, RF surface losses, the readout-port capacitance and winding flux linkages:
// everything in the results document that the figures of merit (Psi, L_p, W, F, cost) do not need.
// Sensitivity evaluations skip it (SolveOptions::minimal_post).
void AxiModel::post_fields(const SolveOptions& o, double Lp, json& checks,
                           std::map<std::string, double>& peak_region, double& peak_all,
                           std::map<std::string, double>& sc_peak, std::map<std::string, double>& sc_peak_regular) {
  const Space& sp = *sp_;
  const mfem::Mesh& m = sp.mesh;
  const int ne = m.GetNE();
  json& R = results_;
  json& warnings = R["warnings"];
  const RefTable& tab = sp.table(sp.quad_rule());
  auto is_excluded_static = [&](int e) {
    const spec::Region* g = d_.find_region(region_name(m.GetAttribute(e)));
    return g && d_.materials.at(g->material).kind == spec::MaterialKind::Superconductor;
  };
  (void)o;
  // ------------------------------------------------------------ peak fields
  const int K = 2 * sp.order + 2;
  const auto& lat = lattice(K);
  const RefTable& ltab = sp.table(lat);
  std::vector<std::string> attr_region(m.attributes.Max() + 1);
  for (int a = 0; a <= m.attributes.Max(); ++a) attr_region[a] = region_name(a);
  const int nth = omp_get_max_threads();
  std::vector<std::map<std::string, double>> peak_t(nth);
  std::vector<double> pk(nth, 0.0), pkr(nth, 0.0), pkz(nth, 0.0);
  std::vector<std::string> pkw(nth);
#pragma omp parallel
  {
    const int tid = omp_get_thread_num();
    PointEval pe;
#pragma omp for schedule(dynamic, 256)
    for (int e = 0; e < ne; ++e) {
      if (is_excluded_static(e)) continue;
      const std::string& reg = attr_region[m.GetAttribute(e)];
      double& pr = peak_t[tid][reg];
      for (int q = 0; q < ltab.nq; ++q) {
        sp.eval(e, ltab, q, pe);
        Sample s = eval_pe(e, pe);
        double B = std::sqrt(s.Br * s.Br + s.Bz * s.Bz + s.Bphi * s.Bphi);
        pr = std::max(pr, B);
        if (B > pk[tid]) {
          pk[tid] = B;
          pkr[tid] = pe.r;
          pkz[tid] = pe.z;
          pkw[tid] = reg;
        }
      }
    }
  }
  double peak_r = 0, peak_z = 0;
  std::string peak_where;
  for (int t = 0; t < nth; ++t) {
    for (auto& [k, v] : peak_t[t]) peak_region[k] = std::max(peak_region[k], v);
    if (pk[t] > peak_all) {
      peak_all = pk[t];
      peak_r = pkr[t];
      peak_z = pkz[t];
      peak_where = pkw[t];
    }
  }
  // superconductor surfaces: fields on the non-superconducting side
  std::map<std::string, std::array<double, 2>> sc_peak_at;
  std::map<std::string, double> sc_force_z;          // reported: the volume form, or the surface form as fallback
  std::map<std::string, double> sc_force_surface_z;  // the surface integral of the magnetic pressure
  std::map<std::string, std::string> sc_body_of;                // superconducting region -> its body (merged regions)
  std::map<std::string, std::vector<std::string>> sc_body_regions;  // body -> its regions
  // Convex sharp corners of superconductors (and sheet ends): the vacuum field is singular there, so
  // the surface peak near them grows under refinement. Detected from the curved boundary tangents.
  struct Corner {
    std::string body;
    double r, z, angle_deg, delta;
  };
  std::vector<Corner> corners;
  {
    auto sc_elem = [&](int e) {
      const spec::Region* g = d_.find_region(region_name(m.GetAttribute(e)));
      return g && d_.materials.at(g->material).kind == spec::MaterialKind::Superconductor;
    };
    struct End {
      double tx, ty, len;  // outgoing unit tangent and edge length
      int sc_elem;
    };
    std::map<int, std::vector<End>> at_vertex;
    mfem::Array<int> fv;
    for (int f = 0; f < m.GetNumFaces(); ++f) {
      int e1, e2;
      m.GetFaceElements(f, &e1, &e2);
      if (e1 < 0 || e2 < 0 || sc_elem(e1) == sc_elem(e2)) continue;
      const int sce = sc_elem(e1) ? e1 : e2;
      m.GetFaceVertices(f, fv);
      mfem::ElementTransformation* T = const_cast<mfem::Mesh&>(m).GetFaceTransformation(f);
      mfem::IntegrationPoint ip;
      double len = 0;
      for (int k = 0; k < 2; ++k) {
        ip.x = k;
        T->SetIntPoint(&ip);
        const mfem::DenseMatrix& J = T->Jacobian();
        double tx = J(0, 0), ty = J(1, 0), n = std::hypot(tx, ty);
        len = std::max(len, n);
        if (k == 1) { tx = -tx; ty = -ty; }
        at_vertex[fv[k]].push_back({tx / n, ty / n, n, sce});
      }
    }
    for (auto& [v, ends] : at_vertex) {
      if (ends.size() != 2) continue;  // junctions of several bodies are not classified
      const double* p = m.GetVertex(v);
      if (p[0] <= sp.rtol) continue;
      const End &a = ends[0], &b = ends[1];
      const double cosang = std::clamp(a.tx * b.tx + a.ty * b.ty, -1.0, 1.0);
      const double alpha = std::acos(cosang);  // smaller angle between the two boundary tangents
      // SC side: is the SC element's centroid inside the smaller wedge?
      mfem::Vector c(2);
      {
        mfem::Array<int> ev;
        m.GetElementVertices(a.sc_elem, ev);
        c = 0.0;
        for (int u : ev) { c(0) += m.GetVertex(u)[0] / ev.Size(); c(1) += m.GetVertex(u)[1] / ev.Size(); }
      }
      const double wx = c(0) - p[0], wy = c(1) - p[1];
      const double cab = a.tx * b.ty - a.ty * b.tx, caw = a.tx * wy - a.ty * wx, cwb = wx * b.ty - wy * b.tx;
      const bool inside = (cab >= 0) ? (caw >= 0 && cwb >= 0) : (caw <= 0 && cwb <= 0);
      const double theta = inside ? alpha : 2 * pi - alpha;  // interior angle of the superconductor
      if (theta < 150.0 * pi / 180.0) {
        corners.push_back({region_name(m.GetAttribute(a.sc_elem)), p[0], p[1], theta * 180 / pi,
                           3 * std::max(a.len, b.len)});
      }
    }
    // ends of open superconducting sheets
    for (auto& cv : d_.curves) {
      if (d_.materials.at(cv.material).kind != spec::MaterialKind::Superconductor) continue;
      const int attr = mb_.attr_of_curve.at(cv.name);
      std::map<int, int> deg;
      std::map<int, double> elen;
      for (int f = 0; f < m.GetNumFaces(); ++f) {
        if (sp.face_bdr_attr[f] != attr) continue;
        m.GetFaceVertices(f, fv);
        const double* p0 = m.GetVertex(fv[0]);
        const double* p1 = m.GetVertex(fv[1]);
        const double L = std::hypot(p1[0] - p0[0], p1[1] - p0[1]);
        for (int k = 0; k < 2; ++k) {
          ++deg[fv[k]];
          elen[fv[k]] = std::max(elen[fv[k]], L);
        }
      }
      for (auto& [v, n] : deg) {
        const double* p = m.GetVertex(v);
        if (n == 1 && p[0] > sp.rtol) corners.push_back({cv.name, p[0], p[1], 0.0, 3 * elen[v]});
      }
    }
  }
  auto near_corner = [&](const std::string& body, double r, double z) -> const Corner* {
    for (auto& c : corners)
      if (c.body == body && std::hypot(r - c.r, z - c.z) < c.delta) return &c;
    return nullptr;
  };
  {
    const mfem::IntegrationRule& ir1 = mfem::IntRules.Get(mfem::Geometry::SEGMENT, 2 * sp.order + 6);
    mfem::IntegrationRule lat1;
    for (int i = 0; i <= K; ++i) {
      mfem::IntegrationPoint ip;
      ip.x = double(i) / K;
      lat1.Append(ip);
    }
    auto is_sc_elem = [&](int e) {
      const spec::Region* g = d_.find_region(region_name(m.GetAttribute(e)));
      return g && d_.materials.at(g->material).kind == spec::MaterialKind::Superconductor;
    };
    std::set<int> sc_sheet_attrs;
    for (auto& c : d_.curves) {
      if (d_.materials.at(c.material).kind == spec::MaterialKind::Superconductor) sc_sheet_attrs.insert(mb_.attr_of_curve.at(c.name));
    }
    // Superconducting regions that share a face are one body for the force, as in the 3D engine (named after its
    // alphabetically first region): a force on one of them alone is not defined without the contact stress between
    // them.
    {
      std::map<std::string, std::string> parent;
      std::function<std::string(const std::string&)> root = [&](const std::string& a) {
        return parent[a] == a ? a : parent[a] = root(parent[a]);
      };
      for (int e = 0; e < ne; ++e)
        if (is_sc_elem(e)) parent.emplace(region_name(m.GetAttribute(e)), region_name(m.GetAttribute(e)));
      for (int f = 0; f < m.GetNumFaces(); ++f) {
        int e1, e2;
        m.GetFaceElements(f, &e1, &e2);
        if (e1 < 0 || e2 < 0 || !is_sc_elem(e1) || !is_sc_elem(e2)) continue;
        const std::string a = root(region_name(m.GetAttribute(e1))), b = root(region_name(m.GetAttribute(e2)));
        if (a != b) parent[std::max(a, b)] = std::min(a, b);
      }
      for (auto& [reg, p] : parent) {
        (void)p;
        sc_body_of[reg] = root(reg);
        sc_body_regions[root(reg)].push_back(reg);
      }
    }
    auto force_body = [&](const std::string& name) {
      auto it = sc_body_of.find(name);
      return it == sc_body_of.end() ? name : it->second;
    };
    // On a face shared with magnetic material B.n = 0 and H_t is continuous, so the stress on the superconductor is
    // that of a vanishing vacuum gap between them, mu0 |H_t|^2/2 = mu0 (nu |B|)^2/2 with nu the material's (secant)
    // reluctivity there, not |B|^2/(2 mu0) of the material's own field.
    auto magnetic_elem = [&](int e) {
      const spec::Region* g = d_.find_region(region_name(m.GetAttribute(e)));
      if (!g) return false;
      const spec::Material& mt = d_.materials.at(g->material);
      return mt.kind == spec::MaterialKind::Iron || (mt.kind == spec::MaterialKind::Linear && mt.mu_r != 1.0);
    };
    // (B: the field of element e at the point, n: the face's normal, any length and sign)
    auto contact_pressure = [&](int e, const Sample& sm, double nr, double nz) {
      const double B2 = sm.Br * sm.Br + sm.Bz * sm.Bz + sm.Bphi * sm.Bphi;
      if (!magnetic_elem(e)) return B2 / (2 * mu0);
      const double B[3] = {sm.Br, sm.Bz, sm.Bphi}, n[3] = {nr, nz, 0.0};
      return magnetic::gap_pressure(B, secant_nu(e, std::sqrt(B2)), n);
    };
    for (int f = 0; f < m.GetNumFaces(); ++f) {
      int e1, e2;
      m.GetFaceElements(f, &e1, &e2);
      bool sheet = sc_sheet_attrs.count(sp.face_bdr_attr[f]) > 0;
      std::vector<std::pair<int, int>> sides;  // (vacuum-side element, which: 1 or 2), body name
      std::string body;
      if (sheet) {
        for (auto& c : d_.curves) if (mb_.attr_of_curve.at(c.name) == sp.face_bdr_attr[f]) body = c.name;
        if (e1 >= 0 && !is_sc_elem(e1)) sides.push_back({e1, 1});
        if (e2 >= 0 && !is_sc_elem(e2)) sides.push_back({e2, 2});
      } else if (e1 >= 0 && e2 >= 0 && is_sc_elem(e1) != is_sc_elem(e2)) {
        int sc = is_sc_elem(e1) ? e1 : e2;
        body = region_name(m.GetAttribute(sc));
        sides.push_back(is_sc_elem(e1) ? std::make_pair(e2, 2) : std::make_pair(e1, 1));
      }
      if (sides.empty()) continue;
      mfem::FaceElementTransformations* FT = const_cast<mfem::Mesh&>(m).GetFaceElementTransformations(f);
      for (auto [ev, which] : sides) {
        // peak
        for (int q = 0; q < lat1.GetNPoints(); ++q) {
          FT->SetAllIntPoints(&lat1.IntPoint(q));
          const mfem::IntegrationPoint& eip = which == 1 ? FT->GetElement1IntPoint() : FT->GetElement2IntPoint();
          Sample s = eval(ev, eip);
          double B = std::sqrt(s.Br * s.Br + s.Bz * s.Bz + s.Bphi * s.Bphi);
          mfem::Vector xq(2);
          FT->Transform(lat1.IntPoint(q), xq);
          if (B > sc_peak[body]) {
            sc_peak[body] = B;
            sc_peak_at[body] = {xq(0), xq(1)};
          }
          if (!near_corner(body, xq(0), xq(1))) sc_peak_regular[body] = std::max(sc_peak_regular[body], B);
        }
        // Maxwell pressure force (z) on the body: F = -int p n_SC dA, n_SC points from SC into vacuum.
        for (int q = 0; q < ir1.GetNPoints(); ++q) {
          FT->SetAllIntPoints(&ir1.IntPoint(q));
          const mfem::IntegrationPoint& eip = which == 1 ? FT->GetElement1IntPoint() : FT->GetElement2IntPoint();
          Sample s = eval(ev, eip);
          mfem::Vector nor(2), x(2);
          mfem::CalcOrtho(FT->Jacobian(), nor);  // points from element 1 to element 2, |nor| = dl/dxi
          FT->Transform(ir1.IntPoint(q), x);
          double nz_v = (which == 1 ? -nor(1) : nor(1));  // normal pointing from SC side into vacuum element
          // pressure pushes on the body towards the SC: force on body = -p * n_into_vacuum
          sc_force_surface_z[force_body(body)] +=
              -contact_pressure(ev, s, nor(0), nor(1)) * nz_v * 2 * pi * x(0) * ir1.IntPoint(q).weight;
        }
      }
    }
  }
  // Volume ("eggshell") form of the force on each superconducting body (body_layer.hpp, docs/physics/forces.md):
  //   F_z = -int (T_zr dg/dr + T_zz dg/dz) 2 pi r dr dz,   T = (B B^T - |B|^2/2 I)/mu0,
  // with g the layer cutoff interpolated in the field's H1 space: 1 on the body's DOFs, 0 on the DOFs of every other
  // source of stress (windings, magnetic material, the other superconductors, thin magnetic layers, the outer
  // boundary, the edge of a grid background). It holds for the exact field whatever g is, so only the field's error
  // enters, through a smooth functional that converges at the energy rate. The surface integral above samples the
  // field's trace on the body and need not converge; it is reported only when the body touches another source of
  // stress, where no vacuum layer separates them (it is also the integral of the body's `distributions`, but for the
  // contact traction on faces shared with magnetic material).
  struct ScLayer {
    double Fz = 0, delta = 0;
    std::string touches;                // the first thing the body touches (the volume form does not apply)
    std::vector<std::string> touched;   // everything it touches
    double min_elements = 0;            // the thinnest local layer at the body's surface, in element heights
    double min_squeezed_elements = 0;   // the same where an obstacle thins the layer (0: nowhere)
    bool body_sc = false;               // input: the body (or a body of the cluster) is a superconductor
    double min_squeezed_sc = 0;         // the thinnest squeezed layer next to a superconductor (the body's own when it
                                        // is one, else where the nearest obstacle is one; 0: nowhere)
  };
  std::map<std::string, ScLayer> sc_layer, mag_layer;
  // Clusters of touching bodies (superconducting bodies and magnetic regions that share a face): the total force on a
  // cluster is the volume form around it (it is isolated from everything else), whatever splits it among its bodies.
  struct Cluster {
    std::vector<std::string> bodies;  // keys of `forces`, sorted
    std::vector<std::string> regions;
    ScLayer layer;
  };
  std::vector<Cluster> clusters;
  {
    const mfem::FiniteElementSpace& fes = *sp.fes;
    const int nd = sp.ndof(), nf = m.GetNumFaces();
    const int nsub = m.GetNodes() ? 4 : 1;  // straight pieces per curved face, for the distances
    std::set<std::string> winding_regions;
    for (auto& w : d_.windings) winding_regions.insert(w.region);
    std::vector<const spec::Region*> reg_of(ne);
    for (int e = 0; e < ne; ++e) reg_of[e] = d_.find_region(region_name(m.GetAttribute(e)));
    // elements whose stress is not that of the vacuum field: windings, superconductors, magnetic material
    std::vector<char> source(ne, 0);
    for (int e = 0; e < ne; ++e) {
      const spec::Region* g = reg_of[e];
      if (!g) continue;
      const spec::Material& mt = d_.materials.at(g->material);
      source[e] = winding_regions.count(g->name) || mt.kind == spec::MaterialKind::Superconductor ||
                  mt.kind == spec::MaterialKind::Iron || (mt.kind == spec::MaterialKind::Linear && mt.mu_r != 1.0);
    }
    // The edge of a grid background: the tabulated field is cut there (zero outside the grid), a current sheet and a
    // sheet of div B where the identity needs div T = 0, so the elements it crosses are obstacles: g is 0 on them and
    // the layer thins towards them. (A uniform background has no edge.)
    std::vector<char> grid_edge(ne, 0);
    if (bg_.active())
      for (int e = 0; e < ne; ++e) {
        double lo = std::numeric_limits<double>::infinity(), hi = -lo;
        for (int i : sp.edofs(e)) {
          const double ed = bg_.edge_distance(sp.r[i], sp.z[i]);
          lo = std::min(lo, ed);
          hi = std::max(hi, ed);
        }
        if (lo <= 0 && hi >= 0) grid_edge[e] = 1;
      }
    // A background loop's wire is a current where the identity needs div T = 0: the elements within one diameter of
    // it are obstacles too (a wire inside the layer otherwise puts the force on the wire into the body's: measured,
    // the force of a superconducting sphere off by 4 % with a wire just outside its layer and by order 1 inside it).
    // A point dipole lies outside the domain (background.dipole_in_domain), but its field changes by orders of
    // magnitude across an element that reaches near it, which the layer's quadrature does not integrate: an element
    // with a node nearer to a dipole than a fraction of its own diameter is an obstacle as well (as in the 3D engine).
    std::vector<char> wire_near(ne, 0), dipole_near(ne, 0);
    if (bg_.active() && !bg_.legacy()) {
      std::vector<int> loops, dipoles;
      for (int k = 0; k < bg_.n_terms(); ++k) {
        if (bg_.kind(k) == "loop") loops.push_back(k);
        if (bg_.kind(k) == "dipole") dipoles.push_back(k);
      }
      mfem::Array<int> vv;
      for (int e = 0; e < ne && !(loops.empty() && dipoles.empty()); ++e) {
        m.GetElementVertices(e, vv);
        double h = 0, dmin = std::numeric_limits<double>::infinity(), ddip = dmin;
        for (int i = 0; i < vv.Size(); ++i) {
          const double* a = m.GetVertex(vv[i]);
          for (int j = i + 1; j < vv.Size(); ++j) {
            const double* b = m.GetVertex(vv[j]);
            h = std::max(h, std::hypot(a[0] - b[0], a[1] - b[1]));
          }
        }
        for (int i : sp.edofs(e)) {
          const double x[3] = {sp.r[i], 0.0, sp.z[i]};
          for (int k : loops) dmin = std::min(dmin, bg_.term_source_distance(k, x));
          for (int k : dipoles) ddip = std::min(ddip, bg_.term_source_distance(k, x));
        }
        if (dmin < h) wire_near[e] = 1;
        else if (ddip < bgsrc::kDipoleObstacleRatio * h) dipole_near[e] = 1;
      }
    }
    const std::vector<char> region_source = source;
    auto obstacle_name = [&](int e) {
      return region_source[e] ? "region '" + reg_of[e]->name + "'"
             : std::string(wire_near[e]     ? "the wire of a background loop"
                           : dipole_near[e] ? "the neighbourhood of a background dipole"
                                            : "the edge of the background grid");
    };
    for (int e = 0; e < ne; ++e) source[e] = source[e] || grid_edge[e] || wire_near[e] || dipole_near[e];
    // curves that carry stress: superconducting sheets and thin magnetic layers (a normal-conductor sheet is
    // transparent to the static field)
    std::map<int, std::string> stress_curve;
    for (auto& c : d_.curves)
      if (c.thin_layer() || d_.materials.at(c.material).kind == spec::MaterialKind::Superconductor)
        stress_curve[mb_.attr_of_curve.at(c.name)] = c.name;
    std::vector<int> fe1(nf), fe2(nf);
    std::vector<char> on_axis(nf, 0);
    for (int f = 0; f < nf; ++f) {
      m.GetFaceElements(f, &fe1[f], &fe2[f]);
      if (fe2[f] >= 0) continue;
      mfem::Array<int> fv;
      m.GetFaceVertices(f, fv);
      on_axis[f] = m.GetVertex(fv[0])[0] <= sp.rtol && m.GetVertex(fv[1])[0] <= sp.rtol;
    }
    auto pieces = [&](int f, SurfaceDistance& sd, const double* box) {  // box: lo r, lo z, hi r, hi z (or null)
      mfem::ElementTransformation* T = const_cast<mfem::Mesh&>(m).GetFaceTransformation(f);
      mfem::IntegrationPoint ip;
      std::vector<std::array<double, 2>> pts(nsub + 1);
      mfem::Vector x(2);
      double lo[2] = {1e300, 1e300}, hi[2] = {-1e300, -1e300};
      for (int k = 0; k <= nsub; ++k) {
        ip.x = double(k) / nsub;
        T->Transform(ip, x);
        pts[k] = {x(0), x(1)};
        for (int c = 0; c < 2; ++c) lo[c] = std::min(lo[c], x(c)), hi[c] = std::max(hi[c], x(c));
      }
      if (box && (hi[0] < box[0] || hi[1] < box[1] || lo[0] > box[2] || lo[1] > box[3])) return;
      for (int k = 0; k < nsub; ++k) sd.add(pts[k].data(), pts[k + 1].data());
    };
    mfem::Array<int> fd;
    // the layer of one body: g = 1 on the body's DOFs (on a sheet's curve: battr >= 0), 0 on every other source of
    // stress; `out.touches` names an obstacle the body touches (no layer then)
    auto compute_layer = [&](ScLayer& out, const std::function<bool(int)>& in_body, int battr) {
      std::vector<char> cls(nd, 0);  // 1: on the body (g = 1), 2: on an obstacle (g = 0)
      SurfaceDistance bsurf(2), osurf(2), osurf_sc(2);  // osurf_sc: the superconducting obstacles' faces only
      for (int e = 0; e < ne; ++e)
        if (in_body(e))
          for (int i : sp.edofs(e)) cls[i] = 1;
      for (int f = 0; f < nf; ++f) {
        if (battr >= 0) {
          if (sp.face_bdr_attr[f] != battr) continue;
          fes.GetFaceDofs(f, fd);
          for (int i : fd) cls[i] = 1;
          pieces(f, bsurf, nullptr);
        } else if (fe2[f] >= 0 && in_body(fe1[f]) != in_body(fe2[f])) {
          pieces(f, bsurf, nullptr);
        }
      }
      if (bsurf.size() == 0) return;
      bsurf.build();
      // the body of revolution's own size (its 3D bounding box: x and y from -r_max to r_max), so that the same body
      // gets the same layer as in the 3D engine; the meridian section alone would give an off-axis ring a layer of a
      // tenth of its cross-section, an element or so thick
      const double rmax = bsurf.hi(0), zext = bsurf.hi(1) - bsurf.lo(1);
      const double dmax = kLayerFraction * std::sqrt(8 * rmax * rmax + zext * zext), reach = dmax / kLayerObstacleRatio;
      const double box[4] = {bsurf.lo(0) - 2 * reach, bsurf.lo(1) - 2 * reach, bsurf.hi(0) + 2 * reach,
                             bsurf.hi(1) + 2 * reach};
      auto mark = [&](const auto& dofs, const std::string& what) {
        for (int i : dofs) {
          if (cls[i] == 1) {
            if (out.touches.empty()) out.touches = what;
            if (std::find(out.touched.begin(), out.touched.end(), what) == out.touched.end()) out.touched.push_back(what);
          } else {
            cls[i] = 2;
          }
        }
      };
      for (int e = 0; e < ne; ++e)
        if (source[e] && !in_body(e)) mark(sp.edofs(e), obstacle_name(e));
      for (int f = 0; f < nf; ++f) {
        const int e1 = fe1[f], e2 = fe2[f], a = sp.face_bdr_attr[f];
        std::string what;
        bool sc_obstacle = false;
        if (e2 < 0) {
          if (!on_axis[f]) what = "the outer boundary of the domain";
        } else if (a > 0 && a != battr && stress_curve.count(a)) {
          what = "curve '" + stress_curve.at(a) + "'";
          sc_obstacle = d_.material_of_region(stress_curve.at(a)).kind == spec::MaterialKind::Superconductor;
        } else if (source[e1] != source[e2]) {
          const int es = source[e1] ? e1 : e2;
          if (!in_body(es)) {
            what = obstacle_name(es);
            sc_obstacle = reg_of[es] && d_.materials.at(reg_of[es]->material).kind == spec::MaterialKind::Superconductor;
          }
        }
        if (what.empty()) continue;
        fes.GetFaceDofs(f, fd);
        mark(fd, what);
        pieces(f, osurf, box);
        if (sc_obstacle) pieces(f, osurf_sc, box);
      }
      if (!out.touches.empty()) return;
      osurf.build();
      if (osurf_sc.size() > 0) osurf_sc.build();
      // the local layer thickness min(delta_max, ratio d_obstacle) at the midpoint of each face of the body, in heights
      // of the vacuum element there (2 area / face length): below about two the layer's g is under-resolved; it is
      // tracked apart where a superconductor is involved (the body, or the nearest obstacle)
      {
        double mn = std::numeric_limits<double>::infinity(), mns = mn, mnsc = mn;
        mfem::Array<int> fv;
        for (int f = 0; f < nf; ++f) {
          const int e1 = fe1[f], e2 = fe2[f];
          int ev = -1;
          if (battr >= 0) {
            if (sp.face_bdr_attr[f] != battr) continue;
            ev = e1;  // a sheet: one side is enough for the local thickness
          } else if (e2 >= 0 && in_body(e1) != in_body(e2)) {
            ev = in_body(e1) ? e2 : e1;
          }
          if (ev < 0) continue;
          m.GetFaceVertices(f, fv);
          const double* a = m.GetVertex(fv[0]);
          const double* b = m.GetVertex(fv[1]);
          const double len = std::hypot(b[0] - a[0], b[1] - a[1]);
          if (!(len > 0)) continue;
          const double x[2] = {0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])};
          const double d_o = osurf(x, reach);
          const double delta = std::min(dmax, kLayerObstacleRatio * d_o);
          const double el = delta / (2.0 * element_area(sp, ev) / len);
          mn = std::min(mn, el);
          if (delta < dmax) {
            mns = std::min(mns, el);
            if (out.body_sc || (osurf_sc.size() > 0 && osurf_sc(x, reach) <= d_o * (1 + 1e-9))) mnsc = std::min(mnsc, el);
          }
        }
        out.min_elements = std::isfinite(mn) ? mn : 0.0;
        out.min_squeezed_elements = std::isfinite(mns) ? mns : 0.0;
        out.min_squeezed_sc = std::isfinite(mnsc) ? mnsc : 0.0;
      }
      std::vector<double> g(nd, 0.0);
#pragma omp parallel for schedule(static)
      for (int i = 0; i < nd; ++i) {
        if (cls[i] == 1) g[i] = 1.0;
        if (cls[i] != 0) continue;
        const double x[2] = {sp.r[i], sp.z[i]};
        const double db = bsurf(x, dmax);
        if (db >= dmax) continue;
        g[i] = layer_cutoff(db, osurf(x, reach), dmax, kLayerObstacleRatio);
      }
      double Fz = 0;
      // off the default path the background's own stress is left out (its integral over the layer is zero; near a
      // source it is large and its quadrature error is not): T(B_r + B_bg) - T(B_bg), as in the 3D engine
      const bool self_free = bg_.active() && !bg_.legacy();
#pragma omp parallel
      {
        PointEval pe;
#pragma omp for reduction(+ : Fz) schedule(dynamic, 64)
        for (int e = 0; e < ne; ++e) {
          if (source[e]) continue;
          const std::vector<int>& dd = sp.edofs(e);
          bool flat = true;
          for (int i : dd) flat = flat && g[i] == g[dd[0]];
          if (flat) continue;  // grad g = 0
          for (int q = 0; q < tab.nq; ++q) {
            sp.eval(e, tab, q, pe);
            const Sample s = eval_pe(e, pe);
            double gr = 0, gz = 0;
            for (size_t i = 0; i < dd.size(); ++i) {
              gr += g[dd[i]] * pe.dN[2 * i];
              gz += g[dd[i]] * pe.dN[2 * i + 1];
            }
            if (self_free && a_lab_ && !a_lab_->roles()[e].master) {
              double bbr, bbz;
              bg_.B(pe.r, pe.z, bbr, bbz);
              bbr *= static_state_factor_;
              bbz *= static_state_factor_;
              const double rr = s.Br - bbr, rz = s.Bz - bbz;  // the reaction
              const double Tzr = rz * s.Br + bbz * rr;          // Bz Br - bbz bbr
              const double Tzz = rz * (s.Bz + bbz) - 0.5 * (rr * (s.Br + bbr) + rz * (s.Bz + bbz) + s.Bphi * s.Bphi);
              Fz -= 2 * pi * pe.r * pe.w * (Tzr * gr + Tzz * gz) / mu0;
              continue;
            }
            const double B2 = s.Br * s.Br + s.Bz * s.Bz + s.Bphi * s.Bphi;
            Fz -= 2 * pi * pe.r * pe.w * (s.Bz * s.Br * gr + (s.Bz * s.Bz - 0.5 * B2) * gz) / mu0;
          }
        }
      }
      out.Fz = Fz;
      out.delta = dmax;
    };
    for (auto& [b, fsurf] : sc_force_surface_z) {
      (void)fsurf;
      const spec::Region* breg = d_.find_region(b);
      const int battr = breg ? -1 : mb_.attr_of_curve.at(b);  // a sheet: its boundary attribute
      sc_layer[b].body_sc = true;
      compute_layer(sc_layer[b], [&](int e) {
        if (!breg || !reg_of[e]) return false;
        auto it = sc_body_of.find(reg_of[e]->name);
        return it != sc_body_of.end() && it->second == b;
      }, battr);
    }
    // Magnetic bodies (each region of iron or of a linear material with mu_r != 1 that is not a winding): the same
    // volume form, with the total field's vacuum stress in the layer, where the region touches no other source of
    // stress; a region that touches one keeps the surface form (with the virtual-gap traction on faces shared with
    // other magnetic material: the distributed loads below).
    for (const spec::Region& g : d_.regions) {
      if (winding_regions.count(g.name)) continue;
      const spec::Material& mt = d_.materials.at(g.material);
      if (!(mt.kind == spec::MaterialKind::Iron || (mt.kind == spec::MaterialKind::Linear && mt.mu_r != 1.0))) continue;
      compute_layer(mag_layer[g.name], [&](int e) { return reg_of[e] == &g; }, -1);
    }
    {
      // the body of each element (a key of `forces`), joined across shared faces
      std::vector<std::string> body_of(ne);
      for (int e = 0; e < ne; ++e) {
        const spec::Region* g = reg_of[e];
        if (!g || winding_regions.count(g->name)) continue;
        const spec::Material& mt = d_.materials.at(g->material);
        if (mt.kind == spec::MaterialKind::Superconductor) {
          auto it = sc_body_of.find(g->name);
          body_of[e] = "superconductor:" + (it == sc_body_of.end() ? g->name : it->second);
        } else if (mt.kind == spec::MaterialKind::Iron) {
          body_of[e] = "iron:" + g->name;
        } else if (mt.kind == spec::MaterialKind::Linear && mt.mu_r != 1.0) {
          body_of[e] = "magnetic:" + g->name;
        }
      }
      std::map<std::string, std::string> parent;
      std::function<std::string(const std::string&)> root = [&](const std::string& a) {
        return parent[a] == a ? a : parent[a] = root(parent[a]);
      };
      for (int e = 0; e < ne; ++e)
        if (!body_of[e].empty()) parent.emplace(body_of[e], body_of[e]);
      for (int f = 0; f < nf; ++f) {
        const int e1 = fe1[f], e2 = fe2[f];
        if (e2 < 0 || body_of[e1].empty() || body_of[e2].empty() || body_of[e1] == body_of[e2]) continue;
        const std::string a = root(body_of[e1]), b = root(body_of[e2]);
        if (a != b) parent[std::max(a, b)] = std::min(a, b);
      }
      std::map<std::string, std::vector<std::string>> members;
      for (auto& [k, v] : parent) {
        (void)v;
        members[root(k)].push_back(k);
      }
      for (auto& [r, bs] : members) {
        if (bs.size() < 2) continue;
        Cluster c;
        c.bodies = bs;
        std::sort(c.bodies.begin(), c.bodies.end());
        std::set<std::string> in(c.bodies.begin(), c.bodies.end());
        std::set<std::string> regs;
        for (int e = 0; e < ne; ++e)
          if (!body_of[e].empty() && in.count(body_of[e])) regs.insert(reg_of[e]->name);
        c.regions.assign(regs.begin(), regs.end());
        c.layer.body_sc = std::any_of(c.bodies.begin(), c.bodies.end(),
                                      [](const std::string& b) { return b.rfind("superconductor:", 0) == 0; });
        compute_layer(c.layer, [&](int e) { return !body_of[e].empty() && in.count(body_of[e]) > 0; }, -1);
        clusters.push_back(std::move(c));
      }
    }
    for (auto& [b, fsurf] : sc_force_surface_z) {
      const ScLayer& l = sc_layer[b];
      const bool vol = l.delta > 0;
      sc_force_z[b] = vol ? l.Fz : fsurf;
      if (!vol && !l.touches.empty())
        warnings.push_back(strcat(
            "superconductor '", b, "' touches ", l.touches,
            ": no vacuum layer separates them, so its force is the surface integral of the magnetic pressure, which "
            "samples the field at the body's surface and its edges and need not converge under refinement (on faces "
            "shared with magnetic material it takes mu0 |H_t|^2/2, the stress of a vanishing vacuum gap, but not the "
            "stress that stays at the edge of the contact as such a gap closes, so it is not the force through a "
            "closing gap either). The volume form needs a vacuum layer around the body (docs/physics/forces.md).",
            bgsrc::touches_dipole(l.touches) ? bgsrc::kDipoleLayerRemedy : ""));
    }
  }
  json sc_loc = json::object(), jcorners = json::array();
  for (auto& [b, x] : sc_peak_at) {
    sc_loc[b] = {{"r_m", x[0]}, {"z_m", x[1]}};
    if (const Corner* c = near_corner(b, x[0], x[1])) {
      warnings.push_back(strcat("superconductor '", b, "': the peak surface field ", sc_peak[b], " T is at a sharp ",
                                c->angle_deg == 0 ? "sheet edge" : "corner", " (r = ", c->r, ", z = ", c->z,
                                " m) where the field is singular and grows under mesh refinement; away from such "
                                "corners the peak is ", sc_peak_regular[b],
                                " T (superconductor_surface_regular_T). Round the corner (fillet) for a meaningful "
                                "peak field."));
    }
  }
  for (size_t i = 0; i < corners.size() && i < 50; ++i)
    jcorners.push_back({{"body", corners[i].body}, {"r_m", corners[i].r}, {"z_m", corners[i].z},
                        {"interior_angle_deg", corners[i].angle_deg}, {"excluded_radius_m", corners[i].delta}});
  json peaks = {{"B_max_T", peak_all},
                {"B_max_location", {{"r_m", peak_r}, {"z_m", peak_z}, {"region", peak_where}}},
                {"by_region_T", peak_region},
                {"superconductor_surface_T", sc_peak},
                {"superconductor_surface_location", sc_loc},
                {"superconductor_surface_regular_T", sc_peak_regular},
                {"superconductor_sharp_corners", jcorners}};
  R["fields"] = peaks;

  // ------------------------------------------------------------ conductor critical-current margins
  // For every winding made of a named conductor: the operating point (engineering and superconductor
  // current density, peak |B| on the winding and, for a tape, the field angle), the critical current
  // density of the worst point of the winding, the load-line margin (fraction of Jc, and the scale at
  // which the load line meets the critical surface) and the temperature margin.
  // The operating point varies over the winding (an azimuthal winding has a uniform current density,
  // a poloidal one carries J = grad G / r, which falls like 1/r), so every lattice point of the
  // winding is kept and the worst point is the one with the largest J/Jc at the scale asked for.
  struct CondPoint {
    double Bperp = 0, Bpar = 0, B = 0, Je = 0, r = 0, z = 0;
  };
  struct CondOp {
    const spec::Winding* w = nullptr;
    const spec::Conductor* c = nullptr;
    std::shared_ptr<JcLaw> law;
    double area = 0, NI = 0, Jsum = 0;          // Jsum: int |J| dA over the cross-section
    double B_peak = 0, peak_r = 0, peak_z = 0;  // peak |B| on the winding
    std::vector<CondPoint> pts;
  };
  std::vector<CondOp> conds;
  for (auto& w : d_.windings) {
    if (w.conductor.empty()) continue;
    CondOp op;
    op.w = &w;
    op.c = &d_.conductors.at(w.conductor);
    op.law = make_jc(*op.c);
    const double nr = op.c->normal_r, nz = op.c->normal_z;
    const bool azim = w.type == spec::WindingType::Azimuthal;
    AXMP_REQUIRE(azim || (h_lab_ && w.type == spec::WindingType::Poloidal),
                "winding '" + w.name + "' has a conductor but no solved current distribution",
                "/windings", "Conductor margins need an azimuthal or a poloidal winding that carries current.");
    PointEval pe;
    for (int e = 0; e < ne; ++e) {
      if (region_name(m.GetAttribute(e)) != w.region) continue;
      op.area += element_area(sp, e);
      const double Jaz = azim && a_lab_ ? static_state_factor_ * a_lab_->roles()[e].J + (coil_J_.empty() ? 0.0 : coil_J_[e]) : 0.0;
      const int prof = !azim ? h_lab_->roles()[e].profile : -1;
      // |J| at a point: uniform for an azimuthal winding; for a poloidal one the current function
      // gives J_r = -dG/dz / r, J_z = dG/dr / r with G = La + (Lb - La) r u_s.
      auto local_J = [&](const PointEval& q) {
        if (azim) return std::fabs(Jaz);
        if (prof < 0 || q.r <= 0) return 0.0;
        const double dL = h_lab_sol_.Lb[prof] - h_lab_sol_.La[prof];
        const auto& dd = sp.edofs(e);
        double us = 0, dr = 0, dz = 0;
        for (size_t i = 0; i < dd.size(); ++i) {
          us += h_lab_sol_.unit(dd[i]) * q.N[i];
          dr += h_lab_sol_.unit(dd[i]) * q.dN[2 * i];
          dz += h_lab_sol_.unit(dd[i]) * q.dN[2 * i + 1];
        }
        return std::hypot(dL * dz, dL * (us / q.r + dr));
      };
      for (int q = 0; q < tab.nq; ++q) {
        sp.eval(e, tab, q, pe);
        if (azim) op.NI += Jaz * pe.w;
        op.Jsum += local_J(pe) * pe.w;
      }
      for (int q = 0; q < ltab.nq; ++q) {
        sp.eval(e, ltab, q, pe);
        const Sample s = eval_pe(e, pe);
        CondPoint p;
        p.r = pe.r;
        p.z = pe.z;
        const double B2 = s.Br * s.Br + s.Bz * s.Bz + s.Bphi * s.Bphi;
        const double bn = s.Br * nr + s.Bz * nz;
        p.Bperp = std::fabs(bn);
        p.Bpar = std::sqrt(std::max(B2 - bn * bn, 0.0));
        p.B = std::sqrt(B2);
        if (p.B > op.B_peak) { op.B_peak = p.B; op.peak_r = pe.r; op.peak_z = pe.z; }
        p.Je = local_J(pe);
        op.pts.push_back(p);
      }
    }
    AXMP_REQUIRE(op.area > 0, "winding '" + w.name + "' has no elements in the mesh", "/windings");
    if (!azim) op.NI = w.ampere_turns;
    conds.push_back(std::move(op));
  }
  // Keep the sampled operating points for the benchmark rescaling in post().  The public
  // conductor block below is intentionally still produced here, while this compact private
  // representation lets the requirements/cost pass recompute the nonlinear Jc and load line at
  // each benchmark scale without rerunning the field solve.
  json conductor_data = json::object();
  for (auto& op : conds) {
    json points = json::array();
    for (auto& p : op.pts)
      points.push_back({{"Bperp_T", p.Bperp}, {"Bpar_T", p.Bpar}, {"B_T", p.B},
                        {"J_engineering_A_m2", p.Je}, {"r_m", p.r}, {"z_m", p.z}});
    conductor_data[op.w->name] = {{"conductor", op.w->conductor}, {"area_m2", op.area},
                                   {"ampere_turns_A", op.NI}, {"J_engineering_integral_A", op.Jsum},
                                   {"B_peak_T", op.B_peak}, {"B_peak_r_m", op.peak_r},
                                   {"B_peak_z_m", op.peak_z},
                                   {"poloidal", op.w->type != spec::WindingType::Azimuthal},
                                   {"points", std::move(points)}};
  }
  if (!conductor_data.empty()) R["_conductor_data"] = std::move(conductor_data);
  // Margins at a given field scale, current scale and length scale (the first two are equal for
  // amplitude scaling of one geometry; at the cost-optimal size the lengths scale by `lscale`, so the
  // current density scales as field_scale / length_scale).
  auto cond_json = [&](double fscale, double cscale, double lscale = 1.0) {
    json out = json::object();
    for (auto& op : conds) {
      // worst point: the largest fraction of the critical current density at this scale
      const CondPoint* worst = nullptr;
      double frac = -1, jc_w = 0;
      for (auto& p : op.pts) {
        const double J = cscale * p.Je / op.c->fill_factor;
        const double jc = op.law->Jc(fscale * p.Bperp, fscale * p.Bpar, op.c->T_op);
        // Jc = 0 means the field is above the critical surface: a large finite fraction keeps the JSON
        // valid and the cost penalty monotone.
        const double f = jc > 0 ? J / jc : (J > 0 ? 1e30 : 0.0);
        // ties (several points above the critical surface, all at the 1e30 sentinel) go to the
        // largest field, so the reported point does not depend on the element order
        if (f > frac || (f == frac && worst && p.B > worst->B)) { frac = f; jc_w = jc; worst = &p; }
      }
      AXMP_REQUIRE(worst != nullptr, "winding '" + op.w->name + "' has no field evaluation points");
      const double J = cscale * worst->Je / op.c->fill_factor;
      const double Bp = fscale * worst->Bperp, Bt = fscale * worst->Bpar;
      // load line: both the current and the field grow with the magnet current
      const double ss = load_line_scale(*op.law, Bp, Bt, J, op.c->T_op);
      json j = {{"conductor", op.w->conductor},
                {"law", op.law->law()},
                {"T_op_K", op.c->T_op},
                {"fill_factor", op.c->fill_factor},
                {"area_m2", lscale * lscale * op.area},
                {"ampere_turns_A", cscale * lscale * lscale * op.NI},
                {"J_engineering_A_m2", cscale * worst->Je},
                {"J_engineering_mean_A_m2", cscale * op.Jsum / op.area},
                {"J_superconductor_A_m2", J},
                {"B_peak_T", fscale * op.B_peak},
                {"B_peak_location", {{"r_m", lscale * op.peak_r}, {"z_m", lscale * op.peak_z}}},
                {"worst_point",
                 {{"r_m", lscale * worst->r}, {"z_m", lscale * worst->z}, {"B_T", fscale * worst->B},
                  {"B_perp_T", Bp}, {"B_par_T", Bt},
                  {"field_angle_to_tape_deg", std::atan2(Bp, Bt) * 180 / pi}}},
                {"Jc_A_m2", jc_w},
                {"load_line_fraction", frac},
                {"short_sample", {{"scale", ss}, {"J_superconductor_A_m2", ss * J}, {"B_T", ss * fscale * worst->B}}},
                {"ok", frac <= 1.0}};
      if (op.law->temperature_dependent()) {
        const double Tcs = current_sharing_T(*op.law, Bp, Bt, J, op.c->T_op);
        j["current_sharing_T_K"] = Tcs;
        j["temperature_margin_K"] = Tcs - op.c->T_op;
      } else {
        j["temperature_margin"] = "not available: this conductor's Jc does not depend on temperature "
                                  "(a field-only fit or table); give the temperature dependence to get a margin";
      }
      if (jc_w <= 0)
        j["status"] = "the field at the worst point is above the critical surface of this conductor "
                      "(Jc = 0): load_line_fraction is reported as 1e30";
      if (op.w->type != spec::WindingType::Azimuthal)
        j["current_note"] =
            "poloidal winding: the current density is J = grad(G)/r (uniform-resistivity distribution) and "
            "varies over the cross-section; J_engineering_A_m2 is its value at the worst point and "
            "J_engineering_mean_A_m2 the area average. At a sharp inner corner of the winding path J is "
            "singular and the peak grows under mesh refinement, as the superconductor surface field does; "
            "round the corner (shape fillet) for a mesh-independent margin.";
      if (op.law->anisotropic())
        j["note"] = "anisotropic conductor: B_perp is the component normal to the tape plane "
                    "(conductors.tape_normal); the worst point is the point of largest J/Jc on the winding";
      out[op.w->name] = j;
    }
    return out;
  };
  if (!conds.empty()) {
    R["conductors"] = cond_json(1.0, 1.0);
    for (auto& [n, j] : R["conductors"].items()) {
      const double jw = j["J_engineering_A_m2"], jm = j["J_engineering_mean_A_m2"];
      if (jm > 0 && jw > 1.5 * jm)
        warnings.push_back(strcat("winding '", n, "': the current density at the worst point (", jw,
                                  " A/m^2) is ", jw / jm,
                                  " times the area average, i.e. current crowding at a corner of the winding "
                                  "path. There J is singular and the margin grows under mesh refinement; round "
                                  "the corner (shape fillet) or read J_engineering_mean_A_m2, which does not"));
      if (!j["ok"].get<bool>())
        warnings.push_back(strcat("winding '", n, "' runs at ",
                                  j.contains("status") ? std::string("a field above the critical surface")
                                                       : strcat(j["load_line_fraction"].get<double>(),
                                                                " times the critical current density"),
                                  " of its conductor '", j["conductor"].get<std::string>(), "' (",
                                  j["worst_point"]["B_T"].get<double>(), " T, ", j["T_op_K"].get<double>(),
                                  " K): it would not stay superconducting"));
    }
  }

  // A volume form whose layer an obstacle squeezes: a coded warning below one element next to a superconductor (the
  // body, or the obstacle; there the force's error reached several percent below one element), otherwise a finding of
  // kind info below two (the cutoff is under-resolved; next to iron or a winding it cost 1e-4 in the tests)
  auto layer_squeezed = [&](const std::string& body, const ScLayer& l) {
    const bool warn = l.min_squeezed_sc > 0 && l.min_squeezed_sc < 1.0;
    if (!warn && !(l.min_squeezed_elements > 0 && l.min_squeezed_elements < 2.0)) return;
    const double el = warn ? l.min_squeezed_sc : l.min_squeezed_elements;
    spec::EmFinding f{warn ? spec::EmFinding::Kind::warning : spec::EmFinding::Kind::info,
                      Error(warn ? strcat("the vacuum layer of the volume-form force on ", body, " is squeezed to ", el,
                                          " element heights next to a superconductor (below 1: the layer's cutoff is "
                                          "not resolved there, and the force's error reached several percent in the "
                                          "tests)")
                                 : strcat("the vacuum layer of the volume-form force on ", body, " is squeezed by an "
                                          "obstacle to ", el, " element heights somewhere (below 2, the layer's cutoff "
                                          "is under-resolved there; next to iron or a winding this cost about 1e-4 of the "
                                          "force in the tests)"),
                            "/mesh", "Refine the mesh between the body and the obstacle, or leave a wider gap.",
                            model::codes::forces_layer_squeezed,
                            json{{"body", body}, {"layer_min_elements", el}, {"superconductor", warn}}.dump())};
    if (warn) warnings.push_back(coded_warning(f));
    spec::append_finding(d_, std::move(f));
  };
  // ------------------------------------------------------------ winding forces
  json forces = json::object();
  {
    PointEval pe;
    for (int e = 0; e < ne; ++e) {
      std::string reg = region_name(m.GetAttribute(e));
      const spec::Winding* w = nullptr;
      for (auto& ww : d_.windings) if (ww.region == reg) w = &ww;
      if (!w) continue;
      for (int q = 0; q < tab.nq; ++q) {
        sp.eval(e, tab, q, pe);
        Sample s = eval_pe(e, pe);
        json& fw = forces[w->name];
        if (!fw.is_object()) fw = {{"Fz_N", 0.0}, {"radial_force_per_radian_N", 0.0}};
        if (w->type == spec::WindingType::Azimuthal && a_lab_) {
          double J = static_state_factor_ * a_lab_->roles()[e].J + (coil_J_.empty() ? 0.0 : coil_J_[e]);
          fw["Fz_N"] = fw["Fz_N"].get<double>() - 2 * pi * J * s.Br * pe.r * pe.w;
          fw["radial_force_per_radian_N"] = fw["radial_force_per_radian_N"].get<double>() + J * s.Bz * pe.r * pe.w;
        } else if (w->type == spec::WindingType::Poloidal && h_lab_) {
          // G = La + (Lb - La) r u_s  ->  J_r = -dG/dz / r, J_z = dG/dr / r
          int p = h_lab_->roles()[e].profile;
          if (p < 0) continue;  // element of the winding region that carries no current profile
          double dL = h_lab_sol_.Lb[p] - h_lab_sol_.La[p];
          const auto& dd = sp.edofs(e);
          double us = 0, dr = 0, dz = 0;
          for (size_t i = 0; i < dd.size(); ++i) {
            us += h_lab_sol_.unit(dd[i]) * pe.N[i];
            dr += h_lab_sol_.unit(dd[i]) * pe.dN[2 * i];
            dz += h_lab_sol_.unit(dd[i]) * pe.dN[2 * i + 1];
          }
          double dGdr = dL * (us + pe.r * dr), dGdz = dL * pe.r * dz;
          double Jr = -dGdz / pe.r, Jz = dGdr / pe.r;
          fw["Fz_N"] = fw["Fz_N"].get<double>() + 2 * pi * Jr * s.Bphi * pe.r * pe.w;
          fw["radial_force_per_radian_N"] = fw["radial_force_per_radian_N"].get<double>() - Jz * s.Bphi * pe.r * pe.w;
        }
      }
    }
    // the surface form stays in the results as the integral of the body's distributed load (`distributions`, per
    // region)
    for (auto& [b, fz] : sc_force_z) {
      json& fs = forces["superconductor:" + b];
      fs = {{"Fz_N", fz},
            {"method", sc_layer[b].delta > 0 ? "volume (eggshell) Maxwell stress" : "surface Maxwell stress"}};
      if (sc_layer[b].delta > 0) {
        fs["layer_thickness_m"] = sc_layer[b].delta;
        fs["layer_min_elements"] = sc_layer[b].min_elements;
        layer_squeezed("superconductor:" + b, sc_layer[b]);
      }
      if (sc_body_regions.count(b) && sc_body_regions.at(b).size() > 1) fs["regions"] = sc_body_regions.at(b);
    }
  }

  // ----------------------------------------------- winding self-force floor
  // The net axial force a rigid current loop exerts on itself is exactly zero, so whatever the
  // discretization returns for int J_w x B_w(vacuum) is pure error.  For a linear problem the field
  // superposes, so solving the same mesh with winding w alone in vacuum and subtracting that force
  // removes the self-force term and leaves the force from every other source -- including the
  // superconducting screening currents that w itself induces, which are physical.  The removal is
  // algebraically exact only where both solves see the same FE space over the winding (the vacuum
  // problem has no tied superconductor DOFs); otherwise it is as good as the two discretizations
  // agree, which the closure check then measures.
  // The hoop load is NOT corrected: a loop's radial self-repulsion is real.
  std::map<std::string, double> self_Fz, self_hoop;
  if (o.winding_self_force && a_lab_) {
    std::vector<const spec::Winding*> az;
    for (auto& w : d_.windings) {
      if (w.type != spec::WindingType::Azimuthal) continue;
      double jmax = 0;
      for (int e = 0; e < ne; ++e) {
        if (region_name(m.GetAttribute(e)) != w.region) continue;
        jmax = std::max(jmax, std::fabs(static_state_factor_ * a_lab_->roles()[e].J + (coil_J_.empty() ? 0.0 : coil_J_[e])));
      }
      if (jmax > 0) az.push_back(&w);
    }
    // One extra linear solve per powered azimuthal winding.  The limit covers designs with a dozen
    // windings (e.g. ten passive packs); above it the cost would dominate the run, so the estimate is
    // skipped and said so.  `self_force = false` switches the whole thing off.
    const size_t kMaxSelfSolves = 12;
    if (az.size() > kMaxSelfSolves) {
      warnings.push_back(strcat("winding self-force floor not estimated: ", az.size(),
                                " powered azimuthal windings would need one extra linear solve each "
                                "(limit ", kMaxSelfSolves, "); forces carry an unquantified self-force residual"));
    } else {
      if (az.size() > 1)
        log(1, strcat("self-force floor: ", az.size(), " extra vacuum solves (one per powered azimuthal "
                      "winding; pass self_force = false to skip them)"));
      // the vacuum operator is the same for every winding: factor it once (solve_tangent caches the
      // factorization) and solve one right-hand side per winding
      std::vector<ARole> v0(ne);
      for (int e = 0; e < ne; ++e) v0[e].nu = 1.0 / mu0;  // vacuum everywhere: no superconductors, no iron
      PoloidalProblem base(sp, v0, {});
      base.set_open_boundary(kOuterAttr, mb_.domain_radius, 80, mb_.domain_center_z);
      for (const spec::Winding* w : az) {
        std::vector<ARole> vr(v0);
        for (int e = 0; e < ne; ++e)
          if (region_name(m.GetAttribute(e)) == w->region)
            vr[e].J = static_state_factor_ * a_lab_->roles()[e].J + (coil_J_.empty() ? 0.0 : coil_J_[e]);
        PoloidalProblem vac(sp, vr, {});
        vac.set_open_boundary(kOuterAttr, mb_.domain_radius, 80, mb_.domain_center_z);
        std::vector<double> g, gc, y, yc, y0;
        vac.residual(y0, {}, g, gc);  // at y = 0: g = -(source)
        for (double& v : g) v = -v;
        base.solve_tangent(g, {}, y, yc);
        ASolution vs = vac.evaluate(y);
        double fz = 0, fh = 0;
        PointEval pe;
        for (int e = 0; e < ne; ++e) {
          if (vr[e].J == 0.0) continue;
          for (int q = 0; q < tab.nq; ++q) {
            sp.eval(e, tab, q, pe);
            double Br, Bz;
            vac.field(vs, e, pe, Br, Bz);
            fz -= 2 * pi * vr[e].J * Br * pe.r * pe.w;
            fh += vr[e].J * Bz * pe.r * pe.w;
          }
        }
        self_Fz[w->name] = fz;
        self_hoop[w->name] = fh;
      }
    }
  }
  // the same predicate the solver uses to decide whether it must run Newton (axi_poloidal.cpp)
  const bool linear_static = a_lab_ && !std::any_of(a_lab_->roles().begin(), a_lab_->roles().end(),
                                                    [](const ARole& r) { return !r.master && r.bh; });
  for (auto& [name, fz] : self_Fz) {
    if (!forces.contains(name)) continue;
    json& fw = forces[name];
    fw["Fz_self_N"] = fz;                                  // numerical self-force: error bar on Fz_N
    fw["radial_force_per_radian_self_N"] = self_hoop[name];  // physical self-repulsion (not removed)
    if (linear_static) fw["Fz_excluding_self_N"] = fw["Fz_N"].get<double>() - fz;
    else fw["self_force_note"] = "nonlinear iron: Fz_self_N is the self-force residual, i.e. the error bar "
                                 "on Fz_N; it cannot be subtracted because the fields do not superpose";
  }

  // ----------------------------------------- distributed surface loads
  // Maxwell surface traction of the static field, evaluated in the vacuum just outside a body:
  //   t = (1/mu0) [ (B.n) B - |B|^2 n / 2 ],   n = outward unit normal of the body,
  // so that F = int t dA over the body boundary is the total force on everything it encloses
  // (Maxwell's stress theorem; exact where mu = mu0 on the surface).  On a superconductor B.n = 0
  // and t is the magnetic pressure -|B|^2/(2 mu0) n.  Reported per unit meridional length with the
  // azimuth integrated out: (f_r, f_z) = 2 pi r (t_r, t_z) [N/m], so sum(f_z dl) = F_z.
  json distributions = json::object();
  json closure = json::object();
  json jclusters = json::array();
  double sc_Bn_rel = 0;
  {
    auto mat_of_elem = [&](int e) -> const spec::Material* {
      const spec::Region* g = d_.find_region(region_name(m.GetAttribute(e)));
      return g ? &d_.materials.at(g->material) : nullptr;  // null: "air"
    };
    // Bodies whose surface load we report: material bodies and winding regions, plus sheet curves.
    struct Target {
      std::string name, kind;
      std::string region;  // region body (empty for a sheet)
      int curve_attr = -1;
    };
    std::vector<Target> targets;
    for (auto& g : d_.regions) {
      const auto& mt = d_.materials.at(g.material);
      const bool wind = std::any_of(d_.windings.begin(), d_.windings.end(),
                                    [&](auto& w) { return w.region == g.name; });
      std::string kind;
      if (wind) {
        kind = "winding";  // whatever the winding region is made of: it carries current
      } else {
        switch (mt.kind) {
          case spec::MaterialKind::Superconductor: kind = "superconductor"; break;
          case spec::MaterialKind::Conductor: kind = "conductor"; break;
          case spec::MaterialKind::Iron: kind = "iron"; break;
          case spec::MaterialKind::Linear:
            // a magnetizable body feels a real force, and the closure check needs it
            if (mt.mu_r != 1.0) kind = "magnetic";
            break;
          default: break;
        }
      }
      if (!kind.empty()) targets.push_back({g.name, kind, g.name, -1});
    }
    for (auto& c : d_.curves) {
      if (c.thin_layer()) continue;  // forces on thin magnetic layers are not computed
      const auto k = d_.materials.at(c.material).kind;
      targets.push_back({c.name, k == spec::MaterialKind::Superconductor ? "superconductor" : "conductor", "",
                         mb_.attr_of_curve.at(c.name)});
    }
    const mfem::IntegrationRule& irf = mfem::IntRules.Get(mfem::Geometry::SEGMENT, 2 * sp.order + 6);
    // faces carrying a thin magnetic layer: the traction there misses the layer's own stress
    std::set<int> layer_faces;
    {
      std::set<int> lattr;
      for (auto& c : d_.curves)
        if (c.thin_layer()) lattr.insert(mb_.attr_of_curve.at(c.name));
      for (int be = 0; be < m.GetNBE() && !lattr.empty(); ++be)
        if (lattr.count(m.GetBdrAttribute(be))) layer_faces.insert(m.GetBdrElementFaceIndex(be));
    }
    // Consecutive pieces are merged down to this many per body; the merge preserves the integral, so
    // the net force is the same whatever the cap.  0 means "net forces only, no arrays": the arrays
    // are ~160 bytes per sample per body and would otherwise dominate results.json.
    const size_t kMaxSamples = o.force_samples > 0 ? static_cast<size_t>(o.force_samples) : 1;
    const bool want_arrays = o.force_samples > 0;
    for (const Target& tg : targets) {
      // boundary faces of the body, with the exterior element on each side
      std::vector<int> faces;
      std::map<int, std::vector<std::pair<int, int>>> side_of;  // face -> (exterior element, which)
      for (int f = 0; f < m.GetNumFaces(); ++f) {
        int e1, e2;
        m.GetFaceElements(f, &e1, &e2);
        std::vector<std::pair<int, int>> sides;
        if (tg.curve_attr >= 0) {
          if (sp.face_bdr_attr[f] != tg.curve_attr) continue;
          if (e1 >= 0) sides.push_back({e1, 1});
          if (e2 >= 0) sides.push_back({e2, 2});
        } else {
          const bool a = e1 >= 0 && region_name(m.GetAttribute(e1)) == tg.region;
          const bool b = e2 >= 0 && region_name(m.GetAttribute(e2)) == tg.region;
          if (a == b) continue;
          if (a && e2 >= 0) sides.push_back({e2, 2});
          else if (b && e1 >= 0) sides.push_back({e1, 1});
          else continue;  // body touches the domain boundary: no exterior element
        }
        if (sides.empty()) continue;
        faces.push_back(f);
        side_of[f] = sides;
      }
      if (faces.empty()) continue;
      // a magnetic body: its faces carry the traction of magnetic_face_traction (the virtual gap at contacts)
      const bool magnetic_target = tg.kind == "iron" || tg.kind == "magnetic";
      struct ContactPart {
        double Fz = 0, Fz_b = 0, Fz_o = 0, len = 0, jump2 = 0, hg2 = 0;
      };
      std::map<std::string, ContactPart> contact;
      std::vector<LoadSample> raw;
      double Fr_tot = 0, Fz_tot = 0, len_tot = 0, len_nonvac = 0, Bn_max = 0, B_max = 0;
      double s_run = 0;
      mfem::Vector nor(2), x(2);
      for (const auto& chain : order_face_chains(sp, faces)) {
        for (int f : chain) {
          LoadSample smp;
          // tractions are summed over the sides (a sheet is loaded from both faces); the geometry of
          // the piece is taken from the first side only, so `dl` is its true length
          double tr_i = 0, tz_i = 0, nr_i = 0, nz_i = 0, glen = 0;
          bool nonvac_face = false, first_side = true;
          mfem::FaceElementTransformations* FT = const_cast<mfem::Mesh&>(m).GetFaceElementTransformations(f);
          for (auto [ev, which] : side_of[f]) {
            const spec::Material* em = mat_of_elem(ev);
            const double mu_ext = em ? (em->kind == spec::MaterialKind::Linear ||
                                        em->kind == spec::MaterialKind::Iron ? mu0 * em->mu_r : mu0)
                                     : mu0;
            const int eb = which == 1 ? FT->Elem2No : FT->Elem1No;  // the body's element (region targets)
            const std::string ereg = magnetic_target ? region_name(m.GetAttribute(ev)) : std::string();
            for (int q = 0; q < irf.GetNPoints(); ++q) {
              FT->SetAllIntPoints(&irf.IntPoint(q));
              const mfem::IntegrationPoint& eip =
                  which == 1 ? FT->GetElement1IntPoint() : FT->GetElement2IntPoint();
              mfem::CalcOrtho(FT->Jacobian(), nor);  // element 1 -> element 2, |nor| = dl/dxi
              FT->Transform(irf.IntPoint(q), x);
              const double sgn = which == 1 ? -1.0 : 1.0;  // outward normal of the body
              const double nx = sgn * nor(0), ny = sgn * nor(1);
              const double nl = std::hypot(nx, ny);
              if (!(nl > 0)) continue;
              const double ur = nx / nl, uz = ny / nl;
              const double dl = nl * irf.IntPoint(q).weight;
              double tr, tz, Bn = 0, B2 = 0;
              if (magnetic_target) {
                const MagneticTraction mt = magnetic_face_traction(eb, ev, *FT, ur, uz);
                tr = mt.tr;
                tz = mt.tz;
                if (mt.kind == 1) {
                  ContactPart& c = contact[ereg];
                  c.Fz += 2 * pi * x(0) * tz * dl;
                  c.Fz_b += 2 * pi * x(0) * mt.tz_b * dl;
                  c.Fz_o += 2 * pi * x(0) * mt.tz_o * dl;
                  if (first_side) c.len += dl;
                  c.jump2 += 2 * pi * x(0) * mt.Ht_jump2 * dl;
                  c.hg2 += 2 * pi * x(0) * mt.Hg2 * dl;
                }
              } else {
                Sample sv = eval(ev, eip);
                Bn = sv.Br * ur + sv.Bz * uz;
                B2 = sv.Br * sv.Br + sv.Bz * sv.Bz + sv.Bphi * sv.Bphi;
                tr = (Bn * sv.Br - 0.5 * B2 * ur) / mu0;
                tz = (Bn * sv.Bz - 0.5 * B2 * uz) / mu0;
              }
              tr_i += tr * dl;
              tz_i += tz * dl;
              smp.Fr += 2 * pi * x(0) * tr * dl;
              smp.Fz += 2 * pi * x(0) * tz * dl;
              if (first_side) {
                glen += dl;
                smp.r += x(0) * dl;
                smp.z += x(1) * dl;
                nr_i += ur * dl;
                nz_i += uz * dl;
              }
              if (tg.kind == "superconductor") {
                Bn_max = std::max(Bn_max, std::fabs(Bn));
                B_max = std::max(B_max, std::sqrt(B2));
              }
              // a contact face of a magnetic body carries the virtual-gap traction: it is not a face against matter
              if (mu_ext != mu0 && !(magnetic_target && magnetic_element(ev))) nonvac_face = true;
            }
            first_side = false;
          }
          if (!(glen > 0)) continue;
          smp.dl = glen;
          smp.r /= glen;
          smp.z /= glen;
          smp.tr = tr_i / glen;  // sum of the per-side tractions
          smp.tz = tz_i / glen;
          smp.nr = nr_i / glen;  // outward normal of the first side (a sheet has two)
          smp.nz = nz_i / glen;
          smp.s = s_run + 0.5 * glen;
          s_run += glen;
          if (layer_faces.count(f)) nonvac_face = true;
          if (nonvac_face) len_nonvac += glen;
          Fr_tot += smp.Fr;
          Fz_tot += smp.Fz;
          len_tot += smp.dl;
          raw.push_back(smp);
        }
      }
      if (raw.empty()) continue;
      // merge consecutive pieces so the output stays bounded; sum(f_z dl) still equals F_z
      const size_t group = raw.size() <= kMaxSamples ? 1 : (raw.size() + kMaxSamples - 1) / kMaxSamples;
      std::vector<LoadSample> out;
      for (size_t i = 0; i < raw.size(); i += group) {
        LoadSample b;
        for (size_t k = i; k < std::min(i + group, raw.size()); ++k) {
          const LoadSample& a = raw[k];
          b.dl += a.dl;
          b.r += a.r * a.dl;
          b.z += a.z * a.dl;
          b.s += a.s * a.dl;
          b.nr += a.nr * a.dl;
          b.nz += a.nz * a.dl;
          b.tr += a.tr * a.dl;
          b.tz += a.tz * a.dl;
          b.Fr += a.Fr;
          b.Fz += a.Fz;
        }
        for (double* v : {&b.r, &b.z, &b.s, &b.nr, &b.nz, &b.tr, &b.tz}) *v /= b.dl;
        out.push_back(b);
      }
      json jr = json::array(), jz = json::array(), js = json::array(), jdl = json::array();
      json jnr = json::array(), jnz = json::array(), jtr = json::array(), jtz = json::array();
      json jfr = json::array(), jfz = json::array();
      for (const LoadSample& a : out) {
        jr.push_back(a.r); jz.push_back(a.z); js.push_back(a.s); jdl.push_back(a.dl);
        jnr.push_back(a.nr); jnz.push_back(a.nz); jtr.push_back(a.tr); jtz.push_back(a.tz);
        jfr.push_back(a.Fr / a.dl); jfz.push_back(a.Fz / a.dl);
      }
      json dist = {{"kind", tg.kind}, {"geometry", "surface"}, {"Fz_N", Fz_tot}, {"Fr_N", Fr_tot},
                   {"length_m", len_tot}, {"samples", want_arrays ? out.size() : 0}, {"faces", raw.size()},
                   {"exterior_nonvacuum_fraction", len_tot > 0 ? len_nonvac / len_tot : 0.0}};
      if (want_arrays) {
        dist.update({{"r_m", jr}, {"z_m", jz}, {"arclength_m", js}, {"dl_m", jdl},
                     {"n_r", jnr}, {"n_z", jnz},
                     {"traction_r_Pa", jtr}, {"traction_z_Pa", jtz},
                     {"f_r_N_per_m", jfr}, {"f_z_N_per_m", jfz}});
      }
      std::string key = tg.name;
      if (tg.kind == "winding") {
        // The net force on a winding is a tiny residue of two huge opposing tractions (the field
        // jumps by mu0 J t across the conductor), so the surface integral is far less accurate than
        // the volume integral of J x B.  Report it, but say by how much it differs.
        key = tg.name + ":boundary";
        double fz_lor = 0;
        for (auto& w : d_.windings)
          if (w.region == tg.region && forces.contains(w.name)) fz_lor = forces[w.name]["Fz_N"].get<double>();
        dist["Fz_lorentz_N"] = fz_lor;
        dist["note"] = "surface traction on a current-carrying body: the net force is a small difference of "
                       "large opposing tractions and is much less accurate than Fz_lorentz_N (the volume "
                       "integral of J x B, reported as the winding's own 'volume' distribution)";
      }
      distributions[key] = dist;
      if (tg.kind == "superconductor" && B_max > 0) sc_Bn_rel = std::max(sc_Bn_rel, Bn_max / B_max);
      if (len_nonvac > 0.01 * len_tot)
        warnings.push_back(strcat("the distributed surface load of '", tg.name, "' is not reliable on ",
                                  100.0 * len_nonvac / len_tot,
                                  "% of its boundary, where the neighbouring material is not magnetically vacuum "
                                  "or a thin magnetic layer lies on the surface (the Maxwell stress tensor used here "
                                  "assumes mu = mu0 on the surface; forces on layers are not computed)"));
      if (magnetic_target) {
        // isolated: the volume form over a vacuum layer (the surface integral kept as Fz_surface_N); in contact with
        // other magnetic material: the surface form with the virtual-gap traction on the contact faces; touching
        // another source of stress: the surface form
        json fj;
        const ScLayer& l = mag_layer[tg.name];
        if (contact.empty() && l.delta > 0) {
          fj = {{"Fz_N", l.Fz}, {"Fz_surface_N", Fz_tot}, {"method", "volume (eggshell) Maxwell stress"},
                {"layer_thickness_m", l.delta}, {"layer_min_elements", l.min_elements}};
          layer_squeezed(tg.kind + ":" + tg.name, l);
        } else {
          fj = {{"Fz_N", Fz_tot},
                {"method", contact.empty() ? "surface Maxwell stress"
                                           : "surface Maxwell stress with the virtual gap at contacts"}};
          if (!contact.empty()) {
            json cj = json::object();
            for (auto& [nb, c] : contact)
              cj[nb] = {{"Fz_N", c.Fz}, {"Fz_Ht_body_N", c.Fz_b}, {"Fz_Ht_neighbour_N", c.Fz_o}, {"length_m", c.len},
                        {"Ht_jump_relative", c.hg2 > 0 ? std::sqrt(c.jump2 / c.hg2) : 0.0}};
            fj["contact"] = cj;
          }
          // what else keeps the body from the volume form (the neighbours of `contact` aside)
          std::string other;
          for (const std::string& t : l.touched) {
            bool nb = false;
            for (auto& [n, c] : contact) nb = nb || t == "region '" + n + "'";
            if (!nb) other += (other.empty() ? "" : ", ") + t;
          }
          if (!other.empty()) {
            fj["touches"] = other;
            // next to a dipole the surface form is the mesh's limitation, not a contact: a warning that says how to cure it
            if (bgsrc::touches_dipole(other))
              warnings.push_back(strcat("magnetic body '", tg.name, "' touches ", other,
                                        ": its force is the surface integral of the Maxwell stress, a percent-level "
                                        "estimate, not the volume form.", bgsrc::kDipoleLayerRemedy));
            spec::append_finding(
                d_, {spec::EmFinding::Kind::info,
                     Error(strcat("magnetic body '", tg.name, "' touches ", other,
                                  ": no vacuum layer separates them, so its force is the surface integral of the Maxwell "
                                  "stress", contact.empty() ? "" : " (with the virtual gap at its magnetic contacts)",
                                  ", a percent-level estimate, not the volume form"),
                           "/regions", "Leave a vacuum gap of a few elements around the body for the volume form "
                                       "(docs/physics/forces.md).",
                           model::codes::forces_surface_form, json{{"body", tg.name}, {"touches", other}}.dump())});
          }
        }
        forces[tg.kind + ":" + tg.name] = fj;
      }
    }
    // Volumetric Lorentz load of each winding: f = J x B per unit volume at the element centroids,
    // with the azimuth integrated out, so that sum(f_z dV) is exactly the reported Fz_N.
    for (auto& w : d_.windings) {
      std::vector<LoadSample> cells;  // r, z, dl := dV, Fr, Fz
      PointEval pe;
      double Fr_tot = 0, Fz_tot = 0;
      for (int e = 0; e < ne; ++e) {
        if (region_name(m.GetAttribute(e)) != w.region) continue;
        LoadSample c;
        for (int q = 0; q < tab.nq; ++q) {
          sp.eval(e, tab, q, pe);
          Sample s = eval_pe(e, pe);
          const double dV = 2 * pi * pe.r * pe.w;
          double fr = 0, fz = 0;  // Lorentz force density (N/m^3)
          if (w.type == spec::WindingType::Azimuthal && a_lab_) {
            const double J = static_state_factor_ * a_lab_->roles()[e].J + (coil_J_.empty() ? 0.0 : coil_J_[e]);
            fr = J * s.Bz;
            fz = -J * s.Br;
          } else if (w.type == spec::WindingType::Poloidal && h_lab_) {
            const int p = h_lab_->roles()[e].profile;
            if (p < 0) continue;
            const double dL = h_lab_sol_.Lb[p] - h_lab_sol_.La[p];
            const auto& dd = sp.edofs(e);
            double us = 0, dr = 0, dz = 0;
            for (size_t i = 0; i < dd.size(); ++i) {
              us += h_lab_sol_.unit(dd[i]) * pe.N[i];
              dr += h_lab_sol_.unit(dd[i]) * pe.dN[2 * i];
              dz += h_lab_sol_.unit(dd[i]) * pe.dN[2 * i + 1];
            }
            const double Jr = -dL * pe.r * dz / pe.r, Jz = dL * (us + pe.r * dr) / pe.r;
            fr = -Jz * s.Bphi;
            fz = Jr * s.Bphi;
          }
          c.dl += dV;        // dl holds the volume here
          c.r += pe.r * dV;
          c.z += pe.z * dV;
          c.tr += fr * dV;   // tr/tz hold the volume-weighted density
          c.tz += fz * dV;
          c.Fr += fr * dV;
          c.Fz += fz * dV;
        }
        if (!(c.dl > 0)) continue;
        c.r /= c.dl;
        c.z /= c.dl;
        c.tr /= c.dl;
        c.tz /= c.dl;
        Fr_tot += c.Fr;
        Fz_tot += c.Fz;
        cells.push_back(c);
      }
      if (cells.empty()) continue;
      std::sort(cells.begin(), cells.end(),
                [](const LoadSample& a, const LoadSample& b) { return a.z != b.z ? a.z < b.z : a.r < b.r; });
      const size_t group = cells.size() <= kMaxSamples ? 1 : (cells.size() + kMaxSamples - 1) / kMaxSamples;
      json jr = json::array(), jz = json::array(), jv = json::array();
      json jdr = json::array(), jdz = json::array(), jfr = json::array(), jfz = json::array();
      for (size_t i = 0; i < cells.size(); i += group) {
        LoadSample b;
        for (size_t k = i; k < std::min(i + group, cells.size()); ++k) {
          const LoadSample& a = cells[k];
          b.dl += a.dl;
          b.r += a.r * a.dl;
          b.z += a.z * a.dl;
          b.tr += a.tr * a.dl;
          b.tz += a.tz * a.dl;
          b.Fr += a.Fr;
          b.Fz += a.Fz;
        }
        for (double* v : {&b.r, &b.z, &b.tr, &b.tz}) *v /= b.dl;
        jr.push_back(b.r); jz.push_back(b.z); jv.push_back(b.dl);
        jdr.push_back(b.tr); jdz.push_back(b.tz); jfr.push_back(b.Fr); jfz.push_back(b.Fz);
      }
      json vd = {{"kind", "winding"}, {"geometry", "volume"}, {"Fz_N", Fz_tot}, {"Fr_N", Fr_tot},
                 {"samples", want_arrays ? jr.size() : 0}, {"cells", cells.size()}};
      if (want_arrays) {
        vd.update({{"r_m", jr}, {"z_m", jz}, {"dV_m3", jv},
                   {"force_density_r_N_per_m3", jdr}, {"force_density_z_N_per_m3", jdz},
                   {"f_r_N", jfr}, {"f_z_N", jfz}});
      }
      distributions[w.name] = vd;
    }
    if (sc_Bn_rel > 0)
      checks.push_back({{"name", "superconductor surfaces: normal field B.n = 0"},
                        {"max_Bn_over_Bmax", sc_Bn_rel}});

    // ------------------- clusters of touching bodies: the total by the volume form around the cluster, the sum of the
    // bodies' forces (their surface forms with the contact tractions, which are opposite on the two sides of each
    // contact) and the residual, the error of that split; a coded warning above 1 % of the cluster's largest force
    for (const Cluster& c : clusters) {
      double sum = 0, big = 0;
      for (const std::string& b : c.bodies) {
        const double fz = forces.contains(b) ? forces[b].value("Fz_N", 0.0) : 0.0;
        sum += fz;
        big = std::max(big, std::fabs(fz));
      }
      json jc = {{"bodies", c.bodies}, {"regions", c.regions}, {"bodies_Fz_sum_N", sum}};
      const ScLayer& l = c.layer;
      if (l.delta > 0) {
        const double res = sum - l.Fz;
        big = std::max(big, std::fabs(l.Fz));
        jc.update({{"Fz_N", l.Fz}, {"method", "volume (eggshell) Maxwell stress"}, {"layer_thickness_m", l.delta},
                   {"layer_min_elements", l.min_elements}, {"residual_Fz_N", res},
                   {"residual_relative", big > 0 ? res / big : 0.0}});
        layer_squeezed("the cluster " + quoted_list(c.bodies), l);
        // a superconductor touching magnetic material: the split is not the closing-gap force whatever the residual
        // (opposite errors of the two bodies cancel in their sum)
        const bool with_sc = std::any_of(c.bodies.begin(), c.bodies.end(),
                                         [](const std::string& b) { return b.rfind("superconductor:", 0) == 0; });
        if (std::fabs(res) > 1e-2 * big || with_sc) {
          spec::EmFinding f{spec::EmFinding::Kind::warning,
                            Error(strcat("the touching bodies ", quoted_list(c.bodies), " feel together ", l.Fz,
                                         " N axially (the volume form around them), where ",
                                         std::isfinite(res)
                                             ? strcat("their forces add up to ", sum, " N: the split among them, by "
                                                      "surface tractions with the virtual gap at the contacts, is off "
                                                      "by at least ", res, " N (", 100.0 * std::fabs(res) / big,
                                                      " % of the largest force)")
                                             : std::string("their forces are not finite (their surface tractions take "
                                                           "a law that is not finite at the static field)"),
                                         with_sc ? std::string("; the split between a superconductor and the magnetic "
                                                               "material it touches is not the force through a "
                                                               "closing gap, by more than the residual shows")
                                                 : std::string(""),
                                         "; a force concentrated at the contact's edges, which no face traction "
                                         "carries, is the usual cause"),
                                  "/regions", "Use the cluster's total (forces.clusters); for the forces between the "
                                              "bodies resolve a small vacuum gap between them (docs/physics/forces.md).",
                                  model::codes::forces_contact_split,
                                  json{{"bodies", c.bodies}, {"Fz_N", l.Fz}, {"bodies_Fz_sum_N", sum}}.dump())};
          warnings.push_back(coded_warning(f));
          spec::append_finding(d_, std::move(f));
        }
      } else {
        jc["touches"] = l.touches;
      }
      jclusters.push_back(jc);
    }

    // ------------------- Newton's third law closure: sum of all forces = 0
    // The device is isolated and the field decays, so the axial forces on all its bodies must cancel.
    // What is left measures the accuracy of the force post-processing (on the CORE template 4e-7 of the largest
    // force, with the volume form on the cavity).
    // The scale is the largest force in the device, including the hoop load 2 pi dF/dphi, so that an
    // up/down symmetric design (every Fz exactly 0) is not judged against its own round-off.
    double sum = 0, scale = 0;
    json parts = json::array();
    auto add = [&](const std::string& what, double fz) {
      sum += fz;
      scale = std::max(scale, std::fabs(fz));
      parts.push_back({{"body", what}, {"Fz_N", fz}});
    };
    for (auto& w : d_.windings) {
      if (!forces.contains(w.name)) continue;
      const json& fw = forces[w.name];
      // the self-corrected value when we have it: the raw one carries the self-force floor
      const bool corrected = fw.contains("Fz_excluding_self_N");
      add("winding:" + w.name, fw[corrected ? "Fz_excluding_self_N" : "Fz_N"].get<double>());
      if (corrected) parts.back()["self_force_removed"] = true;
      scale = std::max(scale, 2 * pi * std::fabs(fw.value("radial_force_per_radian_N", 0.0)));
    }
    for (auto& [b, fz] : sc_force_z) add("superconductor:" + b, fz);
    for (auto it = distributions.begin(); it != distributions.end(); ++it) {
      const std::string bk = it.value()["kind"];
      if (bk == "iron" || bk == "magnetic") add(bk + ":" + it.key(), forces[bk + ":" + it.key()]["Fz_N"].get<double>());
    }
    std::vector<std::string> caveats;
    {  // windings whose self-force floor is still inside the Fz_N that went into the sum
      std::string raw;
      for (auto& w : d_.windings)
        if (w.type == spec::WindingType::Azimuthal && forces.contains(w.name) &&
            !forces[w.name].contains("Fz_self_N"))
          raw += (raw.empty() ? "" : ", ") + w.name;
      if (!raw.empty())
        caveats.push_back("the self-force floor of " + raw + " was not estimated (self_force off, or "
                          "too many powered azimuthal windings), so the sum still contains it; it can "
                          "exceed the physical force");
    }
    const bool external = bg_.active();
    if (external) caveats.push_back("an external background field acts on the device: its source lies outside "
                                    "the model, so the forces inside need not sum to zero");
    {  // magnetic bodies whose force is the surface form (in contact, or touching another source of stress)
      std::string surf;
      for (auto& [k, v] : forces.items())
        if ((k.rfind("iron:", 0) == 0 || k.rfind("magnetic:", 0) == 0) && v.is_object() &&
            v.value("method", "").rfind("surface", 0) == 0)
          surf += (surf.empty() ? "" : ", ") + k;
      if (!surf.empty())
        caveats.push_back("the force on " + surf + " is the surface form of the Maxwell stress (the body is in "
                          "contact with, or touches, another source of stress), which converges slowly at corners");
    }
    // A closed axisymmetric poloidal winding feels no net axial force from its own toroidal field:
    //   F_z = int J_r B_phi dV = -2 pi int (mu G / r^2) dG/dz r dr dz = -pi int (mu/r) [G^2] dr,
    // and G vanishes above and below the winding, so the bracket is zero at every radius whatever
    // the cross-section looks like -- provided mu is the same on the way up as on the way down.
    // So there is nothing to estimate in the usual case; it is iron inside the winding's legs, or a
    // second poloidal winding leaving G nonzero at its ends, that would break it.
    {
      const bool iron = std::any_of(d_.regions.begin(), d_.regions.end(), [&](const spec::Region& g) {
        return d_.materials.at(g.material).kind == spec::MaterialKind::Iron;
      });
      int npol = 0;
      for (auto& w : d_.windings)
        if (w.type == spec::WindingType::Poloidal) ++npol;
      if (npol > 0 && (iron || npol > 1))
        caveats.push_back("the axial force on a poloidal winding is identically zero in its own field "
                          "when the permeability is uniform along its legs; with iron or more than one "
                          "poloidal winding that cancellation can break and the residual is not estimated");
    }
    const bool with_layers = std::any_of(d_.curves.begin(), d_.curves.end(), [](auto& c) { return c.thin_layer(); });
    if (with_layers)
      caveats.push_back("the forces on thin magnetic layers are not computed, so the sum leaves them out and is not "
                        "expected to vanish");
    closure = {{"sum_Fz_N", sum}, {"force_scale_N", scale},
               {"relative", scale > 0 ? sum / scale : 0.0}, {"bodies", parts}};
    if (!caveats.empty()) closure["caveats"] = caveats;
    if (!parts.empty())
      checks.push_back({{"name", "Newton's third law: total axial force on all bodies"},
                        {"sum_Fz_N", sum}, {"force_scale_N", scale},
                        {"relative", scale > 0 ? sum / scale : 0.0},
                        {"exact_value", 0.0},
                        {"valid", !external && !with_layers}});
  }
  if (!distributions.empty()) {
    // "distributions"/"closure" are reserved keys of `forces`; a body of that name would collide
    for (const char* k : {"distributions", "closure", "clusters"}) {
      if (forces.contains(k)) {
        forces[std::string("body:") + k] = forces[k];
        forces.erase(k);
        warnings.push_back(strcat("'", k, "' is a reserved key of forces; that body's net force is reported "
                                  "under 'body:", k, "'"));
      }
    }
    forces["distributions"] = distributions;
    forces["closure"] = closure;
    if (!jclusters.empty()) forces["clusters"] = jclusters;
  }
  R["forces"] = forces;

  // ------------------------------------------------------------ data uncertainty of an object law's pickup operator
  // The law report's spread s of the differential permeability (two interpolants of the table) bounds its relative
  // uncertainty, so |delta nu_d| <= s nu_d along the static field (the secant across it is the curve's own, not
  // perturbed). To first order, with the pickup field held: |delta L_p| <= (1/I^2) int (e . B_pick)^2 |delta nu_d| dV
  // over the elements whose model is "differential" and whose signal has a component along the static field
  // (pickup.L_p_data_uncertainty_H), and |delta Gamma| <= (2/I^2) int |H_t . delta H_t| dA on the walls
  // (pickup.losses.surfaces.<b>.Gamma_data_uncertainty).
  bool any_object_law = false;
  for (const spec::Region& g : d_.regions)
    if (small_signal::object_law(d_.materials.at(g.material))) any_object_law = true;
  const bool pol_static = a_lab_ && std::any_of(a_lab_->roles().begin(), a_lab_->roles().end(),
                                                [](const ARole& r) { return !r.master && r.bh; });
  auto object_mat = [&](int e) -> const spec::Material* {
    const spec::Region* g = d_.find_region(region_name(m.GetAttribute(e)));
    if (!g) return nullptr;
    const spec::Material* mt = &d_.materials.at(g->material);
    return small_signal::object_law(*mt) ? mt : nullptr;
  };
  // the element's signal component along the static field (eB, per ampere), the uncertainty dnu of nu_d there and the
  // field's direction (er, ez; the port pickup's signal is toroidal): false where no such component is modelled
  auto pickup_along = [&](int e, const PointEval& pp, const Sample& smp, double& eB, double& dnu, double& er,
                          double& ez) -> bool {
    const spec::Material* mt = object_mat(e);
    if (!mt || small_signal::model_of(*mt) != small_signal::Model::differential) return false;
    const double spread = small_signal::differential_spread(*mt);
    if (h_pick_) {  // the port pickup: along a toroidal static field only
      if (pol_static || !iron_toroidal_) return false;
      double Hp, mu_;
      h_pick_->field(h_pick_sol_, e, pp, Hp, mu_);
      eB = smp.pBphi;
      dnu = spread / mu_;
      return true;
    }
    if (!a_pick_ || !a_lab_ || !poloidal_law_finite_ || a_lab_->roles()[e].master || !a_lab_->roles()[e].bh)
      return false;  // (the pickup took the initial permeability where the law is not finite at the static state)
    double Br, Bz, A;
    static_poloidal(e, pp, Br, Bz, A);
    const double b = std::sqrt(Br * Br + Bz * Bz);
    if (!(b > 0.0)) return false;
    er = Br / b;
    ez = Bz / b;
    eB = er * smp.pBr + ez * smp.pBz;
    dnu = spread * a_lab_->roles()[e].bh->dHdB(b);
    return true;
  };
  if (any_object_law && (a_pick_ || h_pick_)) {
    double u = 0.0;
    PointEval pe;
    for (int e = 0; e < ne; ++e) {
      if (!object_mat(e)) continue;
      for (int q = 0; q < tab.nq; ++q) {
        sp.eval(e, tab, q, pe);
        const Sample smp = eval_pe(e, pe);
        double eB, dnu, er, ez;
        if (pickup_along(e, pe, smp, eB, dnu, er, ez)) u += eB * eB * dnu * 2 * pi * pe.r * pe.w;
      }
    }
    R["pickup"]["L_p_data_uncertainty_H"] = u;
  }

  // ------------------------------------------------------------ RF surface losses of the pickup mode
  // Gamma_b = int |H_t|^2 dA / I^2 over the surfaces of conductor body b (vacuum side);
  // R_eff = R_s(f) Gamma, Q_b = 2 pi f L_p / R_eff, and the loss-weighted T/Q = sum T_b / Q_b.
  if ((a_pick_ || h_pick_) && Lp > 0) {
    auto mat_of = [&](int e) -> const spec::Material* {
      const spec::Region* g = d_.find_region(region_name(m.GetAttribute(e)));
      return g ? &d_.materials.at(g->material) : nullptr;
    };
    auto is_rfc = [&](int e) {
      const auto* mt = mat_of(e);
      return mt && (mt->kind == spec::MaterialKind::Superconductor || mt->kind == spec::MaterialKind::Conductor);
    };
    std::map<int, std::string> sheet_name;
    for (auto& c : d_.curves)
      if (!c.thin_layer()) sheet_name[mb_.attr_of_curve.at(c.name)] = c.name;
    std::map<std::string, double> gamma, gamma_mr;  // gamma_mr: weighted by the magnetoresistance factor of R_s
    std::map<std::string, const spec::Material*> body_mat;
    // H = (H_r, H_z, H_phi) per readout ampere at a point of element e, from the pickup problem's own operator: K B for
    // the azimuthal pickup (the role's tensor, or its reluctivity), H of the port pickup's solution. dH: the first-order
    // change of H for the law's differential-permeability uncertainty (small_signal::along_uncertainty), the pickup field
    // held.
    auto pickup_H = [&](int e, const PointEval& pp, const Sample& smp, double H[3], double dH[3]) {
      H[0] = H[1] = H[2] = dH[0] = dH[1] = dH[2] = 0.0;
      double eB = 0.0, dnu = 0.0, er = 0.0, ez = 0.0;
      const bool along = pickup_along(e, pp, smp, eB, dnu, er, ez);
      if (h_pick_) {
        double Hp, mu_;
        h_pick_->field(h_pick_sol_, e, pp, Hp, mu_);
        H[2] = Hp / I_pick_;
        if (along) dH[2] = dnu * eB;
        return;
      }
      const ARole& ro = a_pick_->roles()[e];
      if (ro.K_at) {
        double K[3];
        ro.K_at(e, pp, K);
        H[0] = K[0] * smp.pBr + K[1] * smp.pBz;
        H[1] = K[1] * smp.pBr + K[2] * smp.pBz;
      } else {
        const double nu = ro.nu_at ? ro.nu_at(e, pp) : ro.nu;
        H[0] = nu * smp.pBr;
        H[1] = nu * smp.pBz;
      }
      if (along) {
        dH[0] = dnu * eB * er;
        dH[1] = dnu * eB * ez;
      }
    };
    std::map<std::string, double> gamma_unc;  // object laws: the first-order data uncertainty of Gamma
    const mfem::IntegrationRule& ir1 = mfem::IntRules.Get(mfem::Geometry::SEGMENT, 2 * sp.order + 6);
    PointEval pe2;
    for (int f = 0; f < m.GetNumFaces(); ++f) {
      int e1, e2;
      m.GetFaceElements(f, &e1, &e2);
      std::vector<std::pair<int, int>> sides;
      std::string body;
      auto it = sheet_name.find(sp.face_bdr_attr[f]);
      if (it != sheet_name.end()) {
        body = it->second;
        body_mat[body] = &d_.materials.at(d_.find_curve(body)->material);
        if (e1 >= 0 && !is_rfc(e1)) sides.push_back({e1, 1});
        if (e2 >= 0 && !is_rfc(e2)) sides.push_back({e2, 2});
      } else if (e1 >= 0 && e2 >= 0 && is_rfc(e1) != is_rfc(e2)) {
        int c = is_rfc(e1) ? e1 : e2;
        body = region_name(m.GetAttribute(c));
        body_mat[body] = mat_of(c);
        sides.push_back(is_rfc(e1) ? std::make_pair(e2, 2) : std::make_pair(e1, 1));
      }
      if (sides.empty()) continue;
      mfem::FaceElementTransformations* FT = const_cast<mfem::Mesh&>(m).GetFaceElementTransformations(f);
      for (auto [ev, which] : sides) {
        for (int q = 0; q < ir1.GetNPoints(); ++q) {
          FT->SetAllIntPoints(&ir1.IntPoint(q));
          const mfem::IntegrationPoint& eip = which == 1 ? FT->GetElement1IntPoint() : FT->GetElement2IntPoint();
          sp.eval_at(ev, eip, pe2);
          Sample smp = eval_pe(ev, pe2);
          const auto* mt = mat_of(ev);
          double mu = (mt && (mt->kind == spec::MaterialKind::Linear || mt->kind == spec::MaterialKind::Iron))
                          ? mu0 * mt->mu_r : mu0;
          // iron: the RF (secant) permeability the pickup solve used, not the initial mu_r
          if (mt && mt->kind == spec::MaterialKind::Iron && mu_rf_iron_) mu = mu_rf_iron_(ev, pe2);
          double H2 =(smp.pBr * smp.pBr + smp.pBz * smp.pBz + smp.pBphi * smp.pBphi) / (mu * mu);
          mfem::Vector nor(2);
          mfem::CalcOrtho(FT->Jacobian(), nor);
          // an object-form law: the tangential H of the pickup solve's own operator (its small-signal model; an
          // anisotropic K gives H a normal component where the static field is oblique to the wall)
          if (mt && small_signal::object_law(*mt)) {
            double H[3], dH[3];
            pickup_H(ev, pe2, smp, H, dH);
            const double nn = nor.Norml2();
            const double nr = nor(0) / nn, nz = nor(1) / nn, Hn = H[0] * nr + H[1] * nz, dHn = dH[0] * nr + dH[1] * nz;
            H2 = H[0] * H[0] + H[1] * H[1] + H[2] * H[2] - Hn * Hn;
            const double cross = H[0] * dH[0] + H[1] * dH[1] + H[2] * dH[2] - Hn * dHn;  // H_t . dH_t
            gamma_unc[body] += 2.0 * std::fabs(cross) * 2 * pi * pe2.r * nn * ir1.IntPoint(q).weight;
          }
          const double dG = H2 * 2 * pi * pe2.r * nor.Norml2() * ir1.IntPoint(q).weight;
          gamma[body] += dG;
          const spec::Material* bm = body_mat[body];
          if (bm && !bm->rf.mr_model.empty()) {
            const double Bs = std::sqrt(smp.Br * smp.Br + smp.Bz * smp.Bz + smp.Bphi * smp.Bphi);
            gamma_mr[body] += dG * bm->rf.Rs_factor(Bs);
          }
        }
      }
    }
    json lj = json::object();
    double TQ_lo = 0, TQ_hi = 0;
    bool have_rf = false;
    const double f_lo = d_.scan.f_min, f_hi = d_.scan.f_max;
    for (auto& [b, G0] : gamma) {
      json e = {{"Gamma", G0}, {"note", "R_eff = R_s(f) * Gamma; Q = 2 pi f L_p / R_eff"}};
      if (any_object_law) e["Gamma_data_uncertainty"] = gamma_unc[b];
      const spec::Material* mt = body_mat[b];
      double G = G0;
      if (mt && !mt->rf.mr_model.empty()) {
        G = gamma_mr[b];
        e["Gamma_magnetoresistance"] = G;
        e["note"] = "R_eff = R_s(f) * Gamma_magnetoresistance (R_s weighted by the local static field); Q = 2 pi f L_p / R_eff";
      }
      if (mt && !mt->rf.model.empty()) {
        have_rf = true;
        double Rl = mt->rf.Rs(f_lo) * G, Rh = mt->rf.Rs(f_hi) * G;
        double Ql = 2 * pi * f_lo * Lp / Rl, Qh = 2 * pi * f_hi * Lp / Rh;
        e["R_eff_ohm"] = {{"f_min", Rl}, {"f_max", Rh}};
        e["Q"] = {{"f_min", Ql}, {"f_max", Qh}};
        e["T_K"] = mt->rf.T_K;
        e["T_over_Q_K"] = {{"f_min", mt->rf.T_K / Ql}, {"f_max", mt->rf.T_K / Qh}};
        TQ_lo += mt->rf.T_K / Ql;
        TQ_hi += mt->rf.T_K / Qh;
      }
      lj[b] = e;
    }
    json losses = {{"surfaces", lj}};
    if (have_rf) {
      losses["T_over_Q_total_K"] = {{"f_min", TQ_lo}, {"f_max", TQ_hi}};
      json cmp = json::array();
      for (auto& bm : d_.benchmarks)
        cmp.push_back({{"benchmark", bm.name}, {"T_over_Q_K", bm.T / bm.Q},
                       {"computed_over_benchmark", {{"f_min", TQ_lo / (bm.T / bm.Q)}, {"f_max", TQ_hi / (bm.T / bm.Q)}}}});
      losses["vs_benchmarks"] = cmp;
      losses["note"] = "only surfaces with rf loss data are included; materials without an rf block are lossless here";
    }
    R["pickup"]["losses"] = losses;
    std::set<std::string> rf_ignored;
    for (auto& g : d_.regions) {
      const spec::Material& gm = d_.materials.at(g.material);
      if (!gm.rf.model.empty() && gm.kind != spec::MaterialKind::Superconductor &&
          gm.kind != spec::MaterialKind::Conductor)
        rf_ignored.insert(g.material);
    }
    for (auto& name : rf_ignored)
      warnings.push_back(strcat("material '", name, "' has an rf block but is not a conductor or superconductor: ",
                                "pickup.losses counts only conductor and superconductor surfaces, so it has no loss"));
  }

  // ------------------------------------------------------------ readout-port gap capacitance
  // Computed by electrostatics_analysis() in cpp/src/axi_electro.cpp: the readout gap is solved as a
  // two-terminal electrostatic problem (pickup.port_capacitance).

  // ------------------------------------------------------------ winding flux linkage (per turn) and currents
  json wj = json::object();
  if (a_lab_) {
    std::map<std::string, double> phi, area_w, jsum;
    PointEval pe;
    for (int e = 0; e < ne; ++e) {
      std::string reg = region_name(m.GetAttribute(e));
      const spec::Winding* w = nullptr;
      for (auto& ww : d_.windings) if (ww.region == reg && ww.type == spec::WindingType::Azimuthal) w = &ww;
      if (!w) continue;
      for (int q = 0; q < tab.nq; ++q) {
        sp.eval(e, tab, q, pe);
        double A = 0, br_, bz_;
        static_poloidal(e, pe, br_, bz_, A);
        phi[w->name] += 2 * pi * pe.r * A * pe.w;
        area_w[w->name] += pe.w;
        jsum[w->name] += (static_state_factor_ * a_lab_->roles()[e].J + (coil_J_.empty() ? 0.0 : coil_J_[e])) * pe.w;
      }
    }
    for (auto& [n, ph] : phi) {
      wj[n] = {{"flux_per_turn_Wb", ph / area_w[n]}, {"ampere_turns_A", jsum[n]}, {"area_m2", area_w[n]}};
    }
  }
  R["windings"] = wj;

}

// ---------------------------------------------------------------- full-wave analysis (beyond MQS)
// Time-harmonic Maxwell at the requested frequencies with the readout driven by I = 1 A (e^{-i omega t}).
// By reciprocity the axion EMF across the readout is V = -i omega kappa Psi(omega) for the effective
// current kappa B_lab, with Psi(omega) = (1/(i omega I)) int E_I . B_lab dV = (1/I) int A_lab . B_I dV
// (up to the exterior of the computational sphere); Psi -> the MQS Psi as omega -> 0.
void AxiModel::fullwave_analysis(const SolveOptions& o) {
  const auto& fw = d_.fullwave;
  if (!fw.enabled) return;
  (void)o;
  Timer timer;
  const Space& sp = *sp_;
  const int ne = sp.mesh.GetNE(), nd = sp.ndof();
  json& R = results_;
  json& warnings = R["warnings"];
  const double eps0 = 1.0 / (mu0 * units::c * units::c);
  const cplx I1(0.0, 1.0);
  std::vector<ElemInfo> info = element_info(d_, sp, [this](int a) { return region_name(a); });
  const bool radiation = fw.boundary == "radiation";
  // k_R uses the outer radius of all regions (coupling.device_radius_m, the R of the g factor)
  const double Rb = mb_.domain_radius, Rdev = R["coupling"].value("device_radius_m", mb_.device_radius);
  std::string driven;
  if (d_.pickup) driven = d_.pickup->kind == spec::Pickup::Kind::Azimuthal ? "TE" : "TM";
  AXMP_REQUIRE(fw.frequencies.empty() || !driven.empty(), "a full-wave frequency sweep needs a pickup (readout)",
              "/fullwave", "Add a pickup, or request only eigenmodes (fullwave.modes).");
  std::vector<std::string> fams = fw.families;
  if (fams.empty() && fw.modes > 0)
    fams = driven.empty() ? std::vector<std::string>{"TE", "TM"} : std::vector<std::string>{driven};
  auto need = [&](const std::string& f) {
    return (driven == f && !fw.frequencies.empty()) ||
           (fw.modes > 0 && std::find(fams.begin(), fams.end(), f) != fams.end());
  };
  std::vector<double> eps(ne);
  for (int e = 0; e < ne; ++e) eps[e] = eps0 * info[e].mat->eps_r;
  // lossy media (dielectric loss tangent, bulk conductivity): one group per material
  std::map<std::string, int> group_of;
  std::vector<const spec::Material*> group_mat;
  std::vector<int> egroup(ne, -1);
  for (int e = 0; e < ne; ++e) {
    const auto* m = info[e].mat;
    if (is_sc(info[e]) || is_cond(info[e]) || (m->tan_delta <= 0 && m->sigma_S_m <= 0)) continue;
    auto it = group_of.find(m->name);
    if (it == group_of.end()) {
      it = group_of.emplace(m->name, static_cast<int>(group_mat.size())).first;
      group_mat.push_back(m);
    }
    egroup[e] = it->second;
  }
  // relative complex permittivity factor eps_c / eps' = 1 + i tan(delta) + i sigma / (omega eps')
  auto eps_factor = [eps0](const spec::Material* m, double w) {
    return cplx(1.0, m->tan_delta + (w > 0 ? m->sigma_S_m / (w * eps0 * m->eps_r) : 0.0));
  };
  std::map<std::string, double> area;
  std::vector<double> earea(ne);
  for (int e = 0; e < ne; ++e) {
    earea[e] = element_area(sp, e);
    area[info[e].region] += earea[e];
  }
  auto iron_mu = [&](int e) -> std::function<double(int, const PointEval&)> {
    if (info[e].mat->kind == spec::MaterialKind::Iron && mu_rf_iron_) return mu_rf_iron_;
    return nullptr;
  };
  // Object magnetic laws: the full wave takes their reversible data at the sweep frequency (the parser requires data
  // covering every swept frequency), along or across the static field that biases each point (fw_bias): the TE
  // stiffness is the reluctivity tensor of the meridional plane (over a poloidal bias; transverse over a toroidal one),
  // the TM mass the permeability of the azimuthal RF field (transverse to a poloidal bias, along a toroidal one); without
  // a static field the data at B = 0. Legacy string laws keep the secant at the static field (iron_mu).
  auto fw_object = [&](int e) -> const spec::Material* {
    return small_signal::object_law(*info[e].mat) ? info[e].mat : nullptr;
  };
  auto te_nu_at = [this](const spec::Material* m) {
    return [this, m](double w, int ee, const PointEval& pp, cplx K[3]) {
      double Br, Bz, Bp;
      const double f = w / (2 * pi);
      if (fw_bias(ee, pp, Br, Bz, Bp) == 1) {
        small_signal::fullwave_tensor_2d(m->bh, f, Br, Bz, K);
        return;
      }
      K[0] = K[2] = 1.0 / small_signal::fullwave_mu(m->bh, f, Bp, false);  // across a toroidal bias, or B = 0
      K[1] = 0.0;
    };
  };
  auto tm_mu_at = [this](const spec::Material* m) {
    return [this, m](double w, int ee, const PointEval& pp) -> cplx {
      double Br, Bz, Bp;
      const double f = w / (2 * pi);
      if (fw_bias(ee, pp, Br, Bz, Bp) == 1) return small_signal::fullwave_mu(m->bh, f, std::hypot(Br, Bz), false);
      return small_signal::fullwave_mu(m->bh, f, Bp, true);  // along a toroidal bias, or B = 0
    };
  };
  // an object-law element whose data have a magnetic loss (Im mu_r > 0 somewhere): its loss is reported
  auto fw_lossy = [&](int e) {
    const spec::Material* m = fw_object(e);
    return m && small_signal::reversible_lossy(m->bh);
  };
  // the permeability of the mesh checks (wavelength, skin depth) at frequency f: the largest |mu| of the data
  auto mu_check = [&](int e, double f) {
    if (const spec::Material* m = fw_object(e)) return mu0 * small_signal::fullwave_max_abs_mu_r(m->bh, f);
    return mu_static_of(info[e]);
  };
  json out = {{"boundary", fw.boundary},
              {"domain_radius_m", Rb},
              {"device_radius_m", Rdev},
              {"bounding_sphere_radius_m", mb_.device_radius},
              {"readout_current_A", 1.0},
              {"convention", "e^{-i omega t}; Z = V/I = R - i omega L; axion EMF V = -i omega kappa Psi(omega)"}};

  // wavelength resolution at the highest frequency
  if (!fw.frequencies.empty()) {
    const double fmax = *std::max_element(fw.frequencies.begin(), fw.frequencies.end());
    double worst = 0;
    std::string where;
    for (int e = 0; e < ne; ++e) {
      if (is_sc(info[e]) || is_cond(info[e])) continue;
      const double h = std::sqrt(4.0 * earea[e] / std::sqrt(3.0));
      const double kh = 2 * pi * fmax * std::sqrt(mu_check(e, fmax) * eps[e]) * h;
      if (kh > worst) { worst = kh; where = info[e].region; }
    }
    out["mesh_kh_max"] = worst;
    if (worst > 0.5 * sp.order)
      warnings.push_back(strcat("full-wave: the mesh is coarse at ", fmax, " Hz (k h = ", worst, " in '", where,
                                "'); refine mesh.size (k h <~ ", 0.5 * sp.order, " for order ", sp.order, ")"));
    // conducting media: the skin depth must be resolved
    double hd_worst = 0;
    std::string hd_where;
    for (int e = 0; e < ne; ++e) {
      const auto* m = info[e].mat;
      if (egroup[e] < 0 || m->sigma_S_m <= 0) continue;
      const double delta = std::sqrt(2.0 / (2 * pi * fmax * mu_check(e, fmax) * m->sigma_S_m));
      const double h = std::sqrt(4.0 * earea[e] / std::sqrt(3.0));
      if (h / delta > hd_worst) { hd_worst = h / delta; hd_where = info[e].region; }
    }
    if (hd_worst > 0) {
      out["mesh_h_over_skin_depth_max"] = hd_worst;
      if (hd_worst > 1.0)
        warnings.push_back(strcat("full-wave: elements in '", hd_where, "' are ", hd_worst,
                                  " skin depths at the highest frequency; eddy currents there are under-resolved "
                                  "(refine the region, or model it as a perfect conductor with surface losses)"));
    }
  }
  const RefTable& tab = sp.table(sp.quad_rule());

  // ------------------------------------------------------------ cavity domain (beta, docs/validation/cavity_2d.md)
  // The connected non-conductor component that contains cavity.interior_point (not crossing perfectly conducting
  // sheets) is the cavity; every other non-conductor element is excluded from the full-wave problems, so the
  // vacuum around the cavity wall adds no modes. Conductors around it stay as they are (TE masters, TM PEC).
  const auto& cav = d_.cavity;
  std::vector<char> in_cav(ne, 1);
  std::set<int> pec_sheet_attr;  // boundary attributes of perfectly conducting sheets (curves)
  for (auto& c : d_.curves) {
    const auto k = d_.materials.at(c.material).kind;
    if (k == spec::MaterialKind::Superconductor || k == spec::MaterialKind::Conductor)
      pec_sheet_attr.insert(mb_.attr_of_curve.at(c.name));
  }
  auto locate = [&](const spec::Vec2& p, int& e, PointEval& pe) {
    mfem::DenseMatrix pts(2, 1);
    pts(0, 0) = p.r;
    pts(1, 0) = p.z;
    mfem::Array<int> eid;
    mfem::Array<mfem::IntegrationPoint> ips;
    const_cast<mfem::Mesh&>(sp.mesh).FindPoints(pts, eid, ips, false);
    e = eid[0];
    if (e >= 0) {
      sp.eval_at(e, ips[0], pe);
      pe.ip = nullptr;
    }
  };
  double V_cav = 0;
  json cav_json;
  if (cav.enabled) {
    int e0 = -1;
    PointEval pe0;
    locate(cav.interior_point, e0, pe0);
    AXMP_REQUIRE(e0 >= 0, strcat("cavity.interior_point (", cav.interior_point.r, ", ", cav.interior_point.z,
                                ") lies outside the mesh"),
                "/cavity/interior_point", "Give a point inside the cavity volume, in metres.");
    if (is_sc(info[e0]) || is_cond(info[e0])) {
      // a point on the cavity/wall interface: FindPoints may return the conductor element; take the
      // non-conductor element next to it (nudges far below any element size)
      const std::string creg = info[e0].region;
      const double dl = 1e-9 * std::max(Rb, 1e-3);
      int e1 = -1;
      PointEval pe1;
      for (auto [dr, dz] : std::vector<std::pair<double, double>>{{1, 0}, {-1, 0}, {0, 1}, {0, -1},
                                                                   {1, 1}, {1, -1}, {-1, 1}, {-1, -1}}) {
        spec::Vec2 q{cav.interior_point.r + dr * dl, cav.interior_point.z + dz * dl};
        if (q.r < 0) continue;
        locate(q, e1, pe1);
        if (e1 >= 0 && !is_sc(info[e1]) && !is_cond(info[e1])) break;
        e1 = -1;
      }
      AXMP_REQUIRE(e1 >= 0, strcat("cavity.interior_point lies inside the conductor region '", creg, "'"),
                  "/cavity/interior_point", "Give a point in the vacuum or dielectric inside the cavity wall.");
      warnings.push_back(strcat("cavity: interior_point (", cav.interior_point.r, ", ", cav.interior_point.z,
                                ") lies on the surface of the conductor region '", creg, "'; the adjacent '",
                                info[e1].region, "' element was used (move the point into the cavity to be explicit)"));
      e0 = e1;
    }
    int nc = 0;
    std::vector<int> comp = components(
        sp, [&](int e) { return !is_sc(info[e]) && !is_cond(info[e]); },
        [&](int f) { return !pec_sheet_attr.count(sp.face_bdr_attr[f]); }, nc);
    const int k0 = comp[e0];
    std::set<std::string> regs;
    for (int e = 0; e < ne; ++e) {
      in_cav[e] = comp[e] == k0;
      if (in_cav[e]) {
        regs.insert(info[e].region);
        PointEval pq;
        for (int q = 0; q < tab.nq; ++q) {
          sp.eval(e, tab, q, pq);
          V_cav += 2 * pi * pq.w * pq.r;
        }
      }
    }
    for (int be = 0; be < sp.mesh.GetNBE(); ++be) {
      if (sp.mesh.GetBdrAttribute(be) != kOuterAttr) continue;
      int e1, e2;
      sp.mesh.GetFaceElements(sp.mesh.GetBdrElementFaceIndex(be), &e1, &e2);
      AXMP_REQUIRE(!(e1 >= 0 && in_cav[e1]),
                  "the cavity selected by cavity.interior_point is not enclosed: it reaches the outer sphere",
                  "/cavity/interior_point",
                  "Close the cavity with conductor regions (e.g. a copper wall) or move the point inside the wall.");
    }
    cav_json = {{"status", "beta (docs/validation/cavity_2d.md)"},
                {"interior_point", {cav.interior_point.r, cav.interior_point.z}},
                {"regions", regs},
                {"volume_m3", V_cav},
                {"excluded_components", nc - 1}};
  }

  // DOF fans: the elements accepted by `ok` that contain DOF d, partitioned by adjacency through faces that are not
  // perfectly conducting sheets. A sheet with the cavity on both sides splits the elements around each of its DOFs
  // into one fan per side; a fan is "clean" unless two of its elements are adjacent through a sheet face, which
  // happens only at a free edge of a sheet (the elements wrap around the edge).
  struct DofFans {
    std::vector<std::vector<int>> fans;
    std::vector<char> clean;
  };
  auto is_sheet_face = [&](int f) { return pec_sheet_attr.count(sp.face_bdr_attr[f]) > 0; };
  auto dof_fans = [&](const std::set<int>& dofs, const std::function<bool(int)>& ok) {
    std::map<int, std::vector<int>> star;
    for (int e = 0; e < ne; ++e)
      if (ok(e))
        for (int dd : sp.edofs(e))
          if (dofs.count(dd)) star[dd].push_back(e);
    std::map<int, DofFans> out;
    for (auto& [dd, els] : star) {
      std::map<int, int> lab;
      for (int e : els) lab[e] = -1;
      DofFans F;
      for (int e : els) {
        if (lab[e] >= 0) continue;
        const int id = static_cast<int>(F.fans.size());
        F.fans.emplace_back();
        F.clean.push_back(1);
        std::vector<int> stack{e};
        lab[e] = id;
        while (!stack.empty()) {
          const int x = stack.back();
          stack.pop_back();
          F.fans[id].push_back(x);
          for (auto [n, f] : sp.nbr[x]) {
            auto it = lab.find(n);
            if (it == lab.end() || it->second >= 0 || is_sheet_face(f)) continue;
            it->second = id;
            stack.push_back(n);
          }
        }
      }
      for (size_t k = 0; k < F.fans.size(); ++k)
        for (int x : F.fans[k])
          for (auto [n, f] : sp.nbr[x]) {
            auto it = lab.find(n);
            if (it != lab.end() && it->second == static_cast<int>(k) && is_sheet_face(f)) F.clean[k] = 0;
          }
      out[dd] = std::move(F);
    }
    return out;
  };

  // ------------------------------------------------------------ TE0 (azimuthal E): u = A_phi
  int pb = -1;
  if (need("TE")) {
    std::vector<int> body_of_elem;
    std::map<int, int> body_of_curve;
    auto bodies = find_bodies(sp, mb_, info, d_, true, body_of_elem, body_of_curve);
    std::vector<Master> masters;
    for (size_t b = 0; b < bodies.size(); ++b) {
      Master m;
      m.name = bodies[b].names.empty() ? "body" : bodies[b].names.front();
      const bool is_pick = driven == "TE" && std::find(bodies[b].names.begin(), bodies[b].names.end(),
                                                       d_.pickup->conductor) != bodies[b].names.end();
      const spec::Superconductor* st = sc_state(d_, bodies[b].names);
      if (bodies[b].on_axis) {
        AXMP_REQUIRE(!is_pick, "the pickup conductor touches the symmetry axis", "/pickup/conductor");
        m.fixed = true;
      } else if (is_pick) {
        m.current = 1.0;
        pb = static_cast<int>(b);
      } else if (st && st->azimuthal_slit) {
        m.current = 0;
      } else {
        m.fixed = true;  // closed loop: no RF fluxoid change
      }
      masters.push_back(m);
    }
    AXMP_REQUIRE(driven != "TE" || pb >= 0, "pickup conductor '" + d_.pickup->conductor + "' not found",
                "/pickup/conductor");
    std::vector<WaveRole> roles(ne);
    for (int e = 0; e < ne; ++e) {
      WaveRole& ro = roles[e];
      if (body_of_elem[e] >= 0) {
        ro.master = true;
        ro.master_id = body_of_elem[e];
        continue;
      }
      if (!in_cav[e]) {  // outside the cavity: not assembled
        ro.excluded = true;
        continue;
      }
      ro.alpha = 1.0 / mu_static_of(info[e]);
      if (auto mu = iron_mu(e)) ro.alpha_at = [mu](int ee, const PointEval& pp) { return 1.0 / mu(ee, pp); };
      if (const spec::Material* m = fw_object(e)) {
        ro.alpha_at = nullptr;
        ro.stiff_at = te_nu_at(m);
      }
      ro.beta = eps[e];
      ro.group = egroup[e];
    }
    if (cav.enabled) {
      // the cut must run along conductors: a cavity DOF shared with an excluded element has to be tied to a body
      // (or lie on the axis), otherwise it would carry a spurious natural (magnetic-wall) condition
      std::vector<char> tied(nd, 0), cut(nd, 0);
      for (int e = 0; e < ne; ++e) {
        if (roles[e].master) for (int dd : sp.edofs(e)) tied[dd] = 1;
        if (roles[e].excluded) for (int dd : sp.edofs(e)) cut[dd] = 1;
      }
      mfem::Array<int> bd;
      for (int be = 0; be < sp.mesh.GetNBE(); ++be)
        if (body_of_curve.count(sp.mesh.GetBdrAttribute(be))) {
          sp.fes->GetBdrElementDofs(be, bd);
          for (int dd : bd) tied[dd] = 1;
        }
      for (int e = 0; e < ne; ++e) {
        if (!in_cav[e]) continue;
        for (int dd : sp.edofs(e))
          AXMP_REQUIRE(!cut[dd] || tied[dd] || sp.r[dd] == 0.0,
                      strcat("the cavity touches the region outside its wall at (r, z) = (", sp.r[dd], ", ", sp.z[dd],
                             ") without a conductor in between"),
                      "/cavity/interior_point", "Close the cavity wall (conductor regions or conducting sheets).");
      }
    }
    fw_te_ = std::make_unique<AxiWave>(sp, roles, masters, body_of_curve);
    {
      std::vector<WaveGroup> gs;
      for (const auto* m : group_mat)  // TE: the permittivity (mass) carries the loss
        gs.push_back({m->name, [](double) { return cplx(1.0); }, [m, eps_factor](double w) { return eps_factor(m, w); }});
      fw_te_->set_groups(gs);
    }
    // persistent circuits: RF flux-linkage change zero
    for (auto& c : d_.circuits) {
      if (c.kind != spec::Circuit::Kind::Persistent) continue;
      Eigen::VectorXd cv = Eigen::VectorXd::Zero(nd);
      PointEval pe;
      for (auto& w : d_.windings) {
        if (w.circuit != c.name) continue;
        const double k = w.turns / area[w.region];
        for (int e = 0; e < ne; ++e) {
          if (info[e].region != w.region) continue;
          const auto& dd = sp.edofs(e);
          for (int q = 0; q < tab.nq; ++q) {
            sp.eval(e, tab, q, pe);
            for (size_t i = 0; i < dd.size(); ++i) cv(dd[i]) += k * pe.w * pe.r * pe.N[i];
          }
        }
      }
      fw_te_->add_constraint("circuit " + c.name, cv);
    }
    fw_te_->set_outer(kOuterAttr, Rb, 1.0 / mu0, radiation, true, fw.dtn_modes, mb_.domain_center_z);
  }

  // ------------------------------------------------------------ TM0 (azimuthal H): u = H' = H - H_MQS
  std::vector<double> m_src, a_vec;  // int mu r H_MQS N_i, int mu r A_lab N_i (per radian, per ampere)
  // an imposed background's part of the domain integral (a diagnostic; a_vec has it already): int mu r A_bg N_i and
  // int mu r A_bg H_MQS / I (per radian)
  std::vector<double> a_bg_vec;
  double psi_mqs_bg = 0;
  double bg_area = 0;          // int r dA over the elements of the TM problem (per radian)
  double bg_area_outside = 0;  // the part outside the background grid, where its field is taken as zero
  int n_cavities = 0;
  // The quadrature points of object-law elements in the driven TM problem. The MQS sums above (m_src, a_vec, a_bg_vec,
  // psi_mqs_bg) and L_p hold the pickup problem's permeability mu_MQS there; at each frequency the sweep adds
  // (mu(omega) - mu_MQS) times the same integrands, so that the impedance -i omega (1/I^2) int mu H_MQS . H dV, its
  // source and Psi take the full-wave permeability at leading order, not only in the correction H'.
  struct TmObjPt {
    int e;
    PointEval pe;
    double h, A, Ab, mu_pick;  // H_MQS per ampere, the static A_phi, the background's A_phi, the pickup's mu
  };
  std::vector<TmObjPt> tm_obj;
  if (need("TM")) {
    std::vector<WaveRole> roles(ne);
    for (int e = 0; e < ne; ++e) {
      WaveRole& ro = roles[e];
      ro.excluded = is_sc(info[e]) || is_cond(info[e]) || !in_cav[e];  // outside the cavity: not assembled
      ro.alpha = 1.0 / eps[e];
      ro.beta = mu_static_of(info[e]);
      ro.beta_at = iron_mu(e);
      if (const spec::Material* m = fw_object(e); m && !ro.excluded) {
        ro.beta_at = nullptr;
        ro.mass_at = tm_mu_at(m);
      }
      ro.group = egroup[e];
    }
    fw_tm_ = std::make_unique<AxiWave>(sp, roles, std::vector<Master>{});
    if (cav.enabled && !pec_sheet_attr.empty()) {
      // Perfectly conducting sheets with the cavity on both sides (irises, baffles): H_phi jumps across them (the
      // surface current), with the natural condition (n x E = 0) on each face. Each extra side of a sheet DOF gets
      // its own copy of the DOF; at a free edge of the sheet the sides join (one DOF).
      auto ok = [&](int e) { return !roles[e].excluded; };
      std::set<int> sdofs;
      std::set<std::string> two_sided;
      for (int e = 0; e < ne; ++e) {
        if (!ok(e)) continue;
        for (auto [n, f] : sp.nbr[e]) {
          if (n < 0 || !ok(n) || !is_sheet_face(f)) continue;
          for (int a : sp.edofs(e))
            for (int b : sp.edofs(n))
              if (a == b) sdofs.insert(a);
          for (auto& c : d_.curves)
            if (mb_.attr_of_curve.at(c.name) == sp.face_bdr_attr[f]) two_sided.insert(c.name);
        }
      }
      std::map<int, std::map<int, int>> remap;
      std::vector<int> src;
      for (auto& [dd, F] : dof_fans(sdofs, ok))
        for (size_t k = 1; k < F.fans.size(); ++k) {
          const int nw = nd + static_cast<int>(src.size());
          src.push_back(dd);
          for (int e : F.fans[k]) remap[e][dd] = nw;
        }
      if (!src.empty()) fw_tm_->split_dofs(std::move(remap), src);
      if (!two_sided.empty()) {
        cav_json["two_sided_sheets"] = two_sided;
        cav_json["TM_split_dofs"] = src.size();
      }
    }
    {
      std::vector<WaveGroup> gs;
      for (const auto* m : group_mat)  // TM: 1/eps (stiffness) carries the loss
        gs.push_back({m->name, [m, eps_factor](double w) { return 1.0 / eps_factor(m, w); }, [](double) { return cplx(1.0); }});
      fw_tm_->set_groups(gs);
    }
    // cavities enclosed by conductors (touching neither the axis nor the outer sphere) keep zero RF toroidal flux
    int nc = 0;
    std::vector<int> comp = components(sp, [&](int e) { return !roles[e].excluded; }, [](int) { return true; }, nc);
    std::vector<char> open(nc, 0);
    for (int e = 0; e < ne; ++e)
      if (comp[e] >= 0) for (int dd : sp.edofs(e)) if (sp.r[dd] == 0.0) open[comp[e]] = 1;
    for (int be = 0; be < sp.mesh.GetNBE(); ++be) {
      if (sp.mesh.GetBdrAttribute(be) != kOuterAttr) continue;
      int e1, e2;
      sp.mesh.GetFaceElements(sp.mesh.GetBdrElementFaceIndex(be), &e1, &e2);
      if (e1 >= 0 && comp[e1] >= 0) open[comp[e1]] = 1;
    }
    // An object law's permeability depends on the frequency: its part of the constraint is set at each frequency, with
    // the change of the MQS field's flux, so that the total RF flux stays that of the MQS field (sum over the points of
    // (mu_MQS - mu(omega)) H_MQS on the right-hand side; mu_MQS is the pickup problem's permeability).
    struct FluxPt {
      int e;
      PointEval pe;
      double h, mu_pick;  // H_MQS per ampere, the pickup problem's permeability
    };
    for (int k = 0; k < nc; ++k) {
      if (open[k]) continue;
      Eigen::VectorXd cv = Eigen::VectorXd::Zero(fw_tm_->ndof());
      PointEval pe;
      std::string name;
      auto obj_pts = std::make_shared<std::vector<FluxPt>>();
      for (int e = 0; e < ne; ++e) {
        if (comp[e] != k) continue;
        if (name.empty()) name = info[e].region;
        const auto& dd = fw_tm_->edofs(e);
        for (int q = 0; q < tab.nq; ++q) {
          sp.eval(e, tab, q, pe);
          if (roles[e].mass_at) {
            double H = 0, mu = 0;
            if (h_pick_) h_pick_->field(h_pick_sol_, e, pe, H, mu);
            obj_pts->push_back({e, pe, h_pick_ ? H / I_pick_ : 0.0, mu});
            obj_pts->back().pe.ip = nullptr;
            continue;
          }
          const double be = roles[e].beta_at ? roles[e].beta_at(e, pe) : roles[e].beta;
          for (size_t i = 0; i < dd.size(); ++i) cv(dd[i]) += be * pe.w * pe.N[i];
        }
      }
      fw_tm_->add_constraint("enclosed cavity (" + name + ")", cv);
      if (!obj_pts->empty()) {
        AxiWave* wave = fw_tm_.get();
        fw_tm_->set_constraint_at(n_cavities, [wave, cv, obj_pts](double w, Eigen::VectorXcd& c, cplx& g) {
          c = cv.cast<cplx>();
          g = 0.0;
          for (const FluxPt& p : *obj_pts) {
            const cplx mu = wave->roles()[p.e].mass_at(w, p.e, p.pe);
            const auto& dd = wave->edofs(p.e);
            for (size_t i = 0; i < dd.size(); ++i) c(dd[i]) += mu * p.pe.w * p.pe.N[i];
            g += (p.mu_pick - mu) * p.h * p.pe.w;
          }
        });
      }
      ++n_cavities;
    }
    fw_tm_->set_outer(kOuterAttr, Rb, 1.0 / eps0, radiation, false, fw.dtn_modes, mb_.domain_center_z);
    if (driven == "TM") {
      AXMP_REQUIRE(h_pick_ != nullptr, "internal: the MQS pickup field is missing");
      m_src.assign(nd, 0.0);
      a_vec.assign(nd, 0.0);
      if (bg_.active()) a_bg_vec.assign(nd, 0.0);
      PointEval pe;
      for (int e = 0; e < ne; ++e) {
        if (roles[e].excluded) continue;
        const auto& dd = sp.edofs(e);
        for (int q = 0; q < tab.nq; ++q) {
          sp.eval(e, tab, q, pe);
          double H, mu;
          h_pick_->field(h_pick_sol_, e, pe, H, mu);
          double Br = 0, Bz = 0, A = 0;
          if (a_lab_) static_poloidal(e, pe, Br, Bz, A);
          if (roles[e].mass_at) {
            const double Ab = bg_.active() && pe.r > 0 ? static_state_factor_ * bg_.psi(pe.r, pe.z) / pe.r : 0.0;
            tm_obj.push_back({e, pe, H / I_pick_, A, Ab, mu});
            tm_obj.back().pe.ip = nullptr;
          }
          for (size_t i = 0; i < dd.size(); ++i) {
            m_src[dd[i]] += mu * pe.r * (H / I_pick_) * pe.N[i] * pe.w;
            a_vec[dd[i]] += mu * pe.r * A * pe.N[i] * pe.w;
          }
          if (bg_.active() && pe.r > 0) {  // the background at the static state's drive factor
            const double Ab = static_state_factor_ * bg_.psi(pe.r, pe.z) / pe.r;
            psi_mqs_bg += mu * pe.r * Ab * (H / I_pick_) * pe.w;
            for (size_t i = 0; i < dd.size(); ++i) a_bg_vec[dd[i]] += mu * pe.r * Ab * pe.N[i] * pe.w;
          }
          if (bg_.active()) {
            bg_area += pe.r * pe.w;
            if (!bg_.inside(pe.r, pe.z)) bg_area_outside += pe.r * pe.w;
          }
        }
      }
    }
  }
  if (need("TM")) out["enclosed_cavities"] = n_cavities;

  // ------------------------------------------------------------ TM: exterior part of the reciprocity integral
  // int_{rho > Rb} A_lab mu0 H' dV with A_lab = sum a_n (Rb/rho)^{n+1} P_n^1 (static multipoles) and
  // H' = sum b_n h_n(k rho)/h_n(k Rb) P_n^1 (outgoing):  2 pi mu0 sum a_n b_n J_n / inv_norm(n)
  // (the MQS pickup field vanishes outside the device, so only Psi gets this term, not Z).
  // With a background, A_lab is the reaction field (its sources lie inside Rb), and a grid background has its own
  // exterior term, int_{rho > Rb} A_bg mu0 H' dV = -mu0 sum b_n G_n(k) / c_n with c_n = sqrt((2n + 1) / (4 pi)) and the
  // moments G_n of axi::BackgroundExterior, which the 3D sweep shares (docs/physics/fullwave_background.md). A uniform
  // background has A_phi ~ rho outside, so its own exterior integral diverges and is left out; A_lab's term (windings,
  // superconductor reactions) is kept, as in 3D.
  struct OutPt {
    int e;
    PointEval pe;
    double c, x;  // r dl / rho^2 (= sin(theta) d theta), cos(theta)
    double rho;   // distance from the domain centre (Rb up to the boundary's curvature error)
  };
  std::vector<OutPt> opts;
  std::vector<double> a_ext;
  const int Next = fw.dtn_modes;
  auto inv_norm = [](int n) { return (2.0 * n + 1.0) / (2.0 * n * (n + 1.0)); };
  const bool bg_grid = bg_.active() && d_.background.type == "grid";
  const bool ext_tail = driven == "TM" && radiation && a_lab_;
  BackgroundExterior bg_ext;      // a grid background outside Rb (its moments)
  std::vector<double> bg_sliver;  // their correction for the slivers between the outer boundary and the sphere Rb
  // the labels, warnings and background diagnostics describe Psi(omega), so only a sweep reports them
  const bool sweep = !fw.frequencies.empty();
  if (sweep && driven == "TM" && radiation && !ext_tail) {
    warnings.push_back("full wave: the exterior reciprocity term of Psi(omega) is omitted (no static field), so "
                       "Psi(omega) depends on mesh.domain_radius above the MQS limit (the MQS Psi does not)");
    out["exterior_term"] = "omitted (no static field)";
  } else if (sweep && ext_tail) {
    out["exterior_term"] = "included";
  }
  if (sweep && driven == "TM" && bg_.active()) {
    out["background"] = {{"type", d_.background.type},
                         {"form", "Psi part (1/I) int A_bg mu H dV with A_bg = psi / r over the domain (the static "
                                  "reciprocal form, as for the static field; Psi_background.volume) and, with the "
                                  "radiating boundary and a grid, outside it (Psi_background.exterior)"}};
    if (bg_grid) {
      // what the sweep sees of the grid, as in 3D: the share of the domain outside it (where the field is taken as
      // zero) and how large A_bg still is on its edge
      const auto& bgs = d_.background;
      double a_max = 0;
      double a_edge = 0;
      const size_t nr = bgs.r.size();
      const size_t nz = bgs.z.size();
      for (size_t j = 0; j < nz; ++j)
        for (size_t i = 1; i < nr; ++i) {
          const double a = std::fabs(bg_.psi(bgs.r[i], bgs.z[j]) / bgs.r[i]);
          a_max = std::max(a_max, a);
          if (i == nr - 1 || j == 0 || j == nz - 1) a_edge = std::max(a_edge, a);
        }
      const double out_frac = bg_area > 0 ? bg_area_outside / bg_area : 0.0;
      const double edge_frac = a_max > 0 ? a_edge / a_max : 0.0;
      out["background"]["physical_volume_outside_grid_fraction"] = out_frac;
      out["background"]["grid_edge_A_over_max"] = edge_frac;
      if (out_frac > 1e-6 && edge_frac > 1e-3)
        warnings.push_back(strcat("full wave: ", out_frac, " of the domain (by volume) lies outside the background "
                                  "grid, whose edge still carries A_bg = psi/r at ", edge_frac, " of its maximum: Psi "
                                  "sees the background cut off there; extend the grid over the domain sphere"));
    }
    if (!radiation) {
      out["exterior_term_background"] = "none (closed: a perfectly conducting sphere at R1, outside which E = 0)";
    } else if (!bg_grid) {
      // a uniform background has A_phi ~ rho outside, so its exterior integral diverges and is left out (A_lab's term,
      // exterior_term, is included)
      out["exterior_term_background"] = "omitted (uniform background: the exterior integral diverges)";
      warnings.push_back("full wave: the exterior reciprocity term of Psi(omega) is omitted for the uniform "
                         "background, whose field fills all space (the design's own static field, its windings and "
                         "superconductor reactions, keeps its term), so Psi(omega) depends on mesh.domain_radius "
                         "above the MQS limit: between R1 and 1.5 R1 it moved by 0.7-44 % at kR = 0.4 and by up to "
                         "159 % at kR = 0.8 in docs/validation/axi_background_exterior.md; vary mesh.domain_radius to "
                         "see how much, or give the magnet's field as a grid to include the term");
    }
  }
  if (ext_tail) {
    const mfem::IntegrationRule& ir = mfem::IntRules.Get(mfem::Geometry::SEGMENT, 2 * sp.order + 14);
    std::vector<double> Pn;
    a_ext.assign(Next + 1, 0.0);
    for (int be = 0; be < sp.mesh.GetNBE(); ++be) {
      if (sp.mesh.GetBdrAttribute(be) != kOuterAttr) continue;
      const int f = sp.mesh.GetBdrElementFaceIndex(be);
      mfem::FaceElementTransformations* FT = const_cast<mfem::Mesh&>(sp.mesh).GetFaceElementTransformations(f);
      if (FT->Elem1No < 0) continue;
      for (int q = 0; q < ir.GetNPoints(); ++q) {
        FT->SetAllIntPoints(&ir.IntPoint(q));
        OutPt p;
        p.e = FT->Elem1No;
        sp.eval_at(p.e, FT->GetElement1IntPoint(), p.pe);
        p.pe.ip = nullptr;
        mfem::Vector nor(2);
        mfem::CalcOrtho(FT->Jacobian(), nor);
        const double zc = p.pe.z - mb_.domain_center_z;  // multipoles about the domain centre (0, z0)
        const double rho = std::hypot(p.pe.r, zc);
        p.c = p.pe.r * nor.Norml2() * ir.IntPoint(q).weight / (rho * rho);
        p.x = zc / rho;
        p.rho = rho;
        double Br = 0, Bz = 0, A = 0;
        if (bg_.active()) {
          // the reaction field only (the background has its own term); master elements hold the total flux
          a_lab_->field(a_lab_sol_, p.e, p.pe, Br, Bz, &A);
          if (a_lab_->roles()[p.e].master && p.pe.r > 0)
            A -= static_state_factor_ * bg_.psi(p.pe.r, p.pe.z) / p.pe.r;
        } else {
          static_poloidal(p.e, p.pe, Br, Bz, A);
        }
        assoc_legendre_p1(p.x, Next, Pn);
        for (int n = 1; n <= Next; ++n) a_ext[n] += inv_norm(n) * p.c * A * Pn[n];
        opts.push_back(std::move(p));
      }
    }
  }
  if (ext_tail && bg_grid && sweep) {
    // the grid up to the sphere inscribed in its box, its exterior multipoles beyond (axi::background_exterior), to
    // the order of the exterior map
    const auto& bgs = d_.background;
    const double z0 = mb_.domain_center_z;
    const double r_max = bgs.r.back();
    const double z_lo = bgs.z.front();
    const double z_hi = bgs.z.back();
    const int panels = background_exterior_panels();
    bg_ext = background_exterior(bg_, r_max, z_lo, z_hi, Rb, z0, Next, panels);
    // quadrature check: the k -> 0 moments again with twice the panels (to order 12)
    double gmax = 0;
    const double quad_change =
        background_exterior_quadrature_check(bg_, r_max, z_lo, z_hi, Rb, z0, panels, bg_ext, &gmax);
    // the slivers between the outer boundary (order-2 geometry) and the sphere Rb: neither the finite-element domain
    // nor the quadrature (from Rb outwards) covers them; first order in (Rb - rho), at rho = Rb, as in 3D
    bg_sliver.assign(Next + 1, 0.0);
    std::vector<double> dy;
    for (const auto& p : opts) {
      if (!(p.pe.r > 0)) continue;
      const double A = static_state_factor_ * bg_.psi(p.pe.r, p.pe.z) / p.pe.r;
      dtheta_y0(p.x, Next, dy);
      for (int n = 1; n <= Next; ++n) bg_sliver[n] += 2 * pi * p.c * (Rb - p.rho) * Rb * Rb * A * dy[n];
    }
    double sliver = 0;
    for (int n = 1; n <= Next; ++n) sliver = std::max(sliver, std::fabs(bg_sliver[n]));
    out["background"]["exterior"] = {
        {"n_max", Next}, {"radial_nodes", bg_ext.rho.size()}, {"panels", panels},
        {"grid_max_distance_from_domain_center_m", std::max(std::hypot(r_max, z_hi - z0), std::hypot(r_max, z_lo - z0))},
        {"continuation_radius_m", bg_ext.rho_s},
        {"continuation_mismatch", bg_ext.tail_mismatch}, {"continuation_samples", bg_ext.tail_samples},
        {"quadrature_relative_change_doubled_panels", quad_change},
        {"sliver_correction_over_moments", gmax > 0 ? sliver / gmax : 0.0},
        {"scope", "int_{rho > Rb} A_bg mu0 H' dV from the outgoing multipoles of H' (n <= n_max, the exterior map's "
                  "order): the grid up to the sphere inscribed in its box (continuation_radius_m), its exterior "
                  "multipoles beyond (continuation_mismatch: relative rms against the grid where the box reaches "
                  "farther; 0 samples: none to compare), or, with no such sphere outside Rb, the grid over its box; "
                  "quadrature check on the k -> 0 moments to order 12; first-order correction for the slivers between "
                  "the outer boundary and the sphere (the same moments as the 3D sweep's, axi::BackgroundExterior)"}};
    out["exterior_term_background"] =
        bg_ext.rho.empty() ? "none (the grid ends inside the domain sphere, where its field is cut off: "
                             "grid_edge_A_over_max)"
        : bg_ext.rho_s > 0 ? "included (grid, then its exterior multipoles)"
                           : "included (grid only: cut at its box)";
    const double edge_frac = out["background"].value("grid_edge_A_over_max", 0.0);
    if (bg_ext.rho.empty() && edge_frac > 1e-3)
      warnings.push_back(strcat("full wave: the background grid ends inside the domain sphere (its farthest point lies "
                                "at rho = ", std::max(std::hypot(r_max, z_hi - z0), std::hypot(r_max, z_lo - z0)),
                                " m, R1 = ", Rb, " m) while A_bg on its edge is still ", edge_frac, " of its maximum: "
                                "the magnet's field beyond the grid is coupled neither inside the domain nor outside "
                                "it; extend the grid beyond the domain sphere, and far enough that its inscribed "
                                "sphere encloses the magnet"));
    if (!(quad_change <= 1e-4))
      warnings.push_back(strcat("full wave: the background's exterior quadrature changes by ", quad_change,
                                " with doubled panels; set AXMP_FW_BG_PANELS above ", panels));
    if (bg_ext.rho_s > 0 && !(bg_ext.tail_mismatch <= 1e-2))
      warnings.push_back(strcat("full wave: beyond the sphere rho = ", bg_ext.rho_s, " m inscribed in the background "
                                "grid, its exterior multipoles differ from the grid by ", bg_ext.tail_mismatch,
                                " (rms): the magnet's sources may reach that sphere; extend the grid so that its "
                                "inscribed sphere encloses them"));
    if (!bg_ext.rho.empty() && bg_ext.rho_s == 0)
      warnings.push_back("full wave: the background grid's inscribed sphere lies inside the domain sphere, so the "
                         "exterior term uses the grid only up to its box, where the magnet's field is cut off; extend "
                         "the grid beyond the domain sphere in every direction");
  }

  // ------------------------------------------------------------ conductor surfaces (RF losses)
  // Gamma_b(omega) = int |H|^2 dA / I^2 on the vacuum side of conductor body b; R_loss = sum R_s(f) Gamma_b.
  struct SurfPt {
    int e;
    PointEval pe;
    double w, mu;
    double mr = 1;  // magnetoresistance factor of R_s at the local static field
    double nr = 0, nz = 0;  // unit face normal pointing out of element e (into the conductor)
    int f = -1;             // mesh face
    std::string body;
    bool object = false;    // an object-law field side: TE takes H from the full-wave operator (tangential part)
  };
  std::vector<SurfPt> spts;
  std::map<std::string, const spec::Material*> body_mat;
  if (!fw.frequencies.empty() || (cav.enabled && cav.losses)) {
    const mfem::Mesh& m = sp.mesh;
    auto is_rfc = [&](int e) { return is_sc(info[e]) || is_cond(info[e]); };
    std::map<int, std::string> sheet_name;
    for (auto& c : d_.curves)
      if (!c.thin_layer()) sheet_name[mb_.attr_of_curve.at(c.name)] = c.name;
    const mfem::IntegrationRule& ir1 = mfem::IntRules.Get(mfem::Geometry::SEGMENT, 2 * sp.order + 6);
    for (int f = 0; f < m.GetNumFaces(); ++f) {
      int e1, e2;
      m.GetFaceElements(f, &e1, &e2);
      std::vector<std::pair<int, int>> sides;
      std::string body;
      auto it = sheet_name.find(sp.face_bdr_attr[f]);
      if (it != sheet_name.end()) {
        body = it->second;
        body_mat[body] = &d_.materials.at(d_.find_curve(body)->material);
        if (e1 >= 0 && !is_rfc(e1)) sides.push_back({e1, 1});
        if (e2 >= 0 && !is_rfc(e2)) sides.push_back({e2, 2});
      } else if (e1 >= 0 && e2 >= 0 && is_rfc(e1) != is_rfc(e2)) {
        const int c = is_rfc(e1) ? e1 : e2;
        body = info[c].region;
        body_mat[body] = info[c].mat;
        sides.push_back(is_rfc(e1) ? std::make_pair(e2, 2) : std::make_pair(e1, 1));
      }
      if (sides.empty()) continue;
      mfem::FaceElementTransformations* FT = const_cast<mfem::Mesh&>(m).GetFaceElementTransformations(f);
      for (auto [ev, which] : sides) {
        for (int q = 0; q < ir1.GetNPoints(); ++q) {
          FT->SetAllIntPoints(&ir1.IntPoint(q));
          const mfem::IntegrationPoint& eip = which == 1 ? FT->GetElement1IntPoint() : FT->GetElement2IntPoint();
          SurfPt p;
          p.e = ev;
          p.body = body;
          sp.eval_at(ev, eip, p.pe);
          p.pe.ip = nullptr;
          mfem::Vector nor(2);
          mfem::CalcOrtho(FT->Jacobian(), nor);
          p.w = 2 * pi * p.pe.r * nor.Norml2() * ir1.IntPoint(q).weight;
          p.nr = nor(0) / nor.Norml2();
          p.nz = nor(1) / nor.Norml2();
          p.f = f;
          {  // orient out of element ev: away from its centroid
            mfem::Array<int> ev_v;
            m.GetElementVertices(ev, ev_v);
            double cr = 0, cz = 0;
            for (int vv : ev_v) {
              cr += m.GetVertex(vv)[0] / ev_v.Size();
              cz += m.GetVertex(vv)[1] / ev_v.Size();
            }
            if ((cr - p.pe.r) * p.nr + (cz - p.pe.z) * p.nz > 0) {
              p.nr = -p.nr;
              p.nz = -p.nz;
            }
          }
          // iron: the RF secant at the static field, the permeability of the TE operator there (alpha_at); without
          // a static field its mu_r
          p.mu = mu_static_of(info[ev]);
          if (auto mu = iron_mu(ev)) p.mu = mu(ev, p.pe);
          p.object = fw_object(ev) != nullptr;
          const spec::Material* bm = body_mat[body];
          if (bm && !bm->rf.mr_model.empty()) {
            Sample smp = eval_pe(ev, p.pe);
            const double Bs = std::sqrt(smp.Br * smp.Br + smp.Bz * smp.Bz + smp.Bphi * smp.Bphi);
            p.mr = bm->rf.Rs_factor(Bs);
          }
          spts.push_back(std::move(p));
        }
      }
    }
  }
  bool have_rf = false;
  for (auto& [b, mt] : body_mat) if (mt && !mt->rf.model.empty()) have_rf = true;

  // ------------------------------------------------------------ object laws: the report
  // fullwave.small_signal.<material>: the model, the static field that biases it, the largest static |B| over the
  // quadrature points and how many lie beyond the tables' last column, whose values are held there
  if (!fw.frequencies.empty()) {
    json ss = json::object();
    std::map<std::string, std::set<std::string>> regions, bias_kind;
    std::map<std::string, double> max_bias;
    std::map<std::string, long> beyond, points;
    std::set<std::string> toroidal_ignored;  // iron in both static fields: the tensor follows the poloidal one
    PointEval pe;
    for (int e = 0; e < ne; ++e) {
      const spec::Material* m = fw_object(e);
      if (!m || !in_cav[e]) continue;
      const std::string& name = m->name;
      regions[name].insert(info[e].region);
      if (a_lab_ && a_lab_->roles()[e].bh && h_lab_ && h_lab_sol_.G_elem[e] != 0.0) toroidal_ignored.insert(name);
      const double last = std::min(m->bh.mu_r_parallel.B_T.back(), m->bh.mu_r_transverse.B_T.back());
      for (int q = 0; q < tab.nq; ++q) {
        sp.eval(e, tab, q, pe);
        double Br, Bz, Bp;
        const int k = fw_bias(e, pe, Br, Bz, Bp);
        const double B = k == 1 ? std::hypot(Br, Bz) : Bp;
        bias_kind[name].insert(k == 1 ? "poloidal" : k == 2 ? "toroidal" : "none");
        max_bias[name] = std::max(max_bias[name], B);
        ++points[name];
        if (B > last) ++beyond[name];
      }
    }
    for (const auto& [name, regs] : regions) {
      const spec::Material& m = d_.materials.at(name);
      const auto& p = m.bh.mu_r_parallel;
      const auto& t = m.bh.mu_r_transverse;
      ss[name] = {{"model", m.bh.small_signal_model},
                  {"source", "given"},
                  {"regions", regs},
                  {"static_field", bias_kind[name]},
                  {"max_bias_T", max_bias[name]},
                  {"B_last_column_T", std::min(p.B_T.back(), t.B_T.back())},
                  {"points_beyond_last_column", beyond[name]},
                  {"points", points[name]},
                  {"f_Hz_rows", {std::max(p.f_Hz.front(), t.f_Hz.front()), std::min(p.f_Hz.back(), t.f_Hz.back())}},
                  {"magnetic_loss", small_signal::reversible_lossy(m.bh)},
                  {"dispersive", small_signal::reversible_dispersive(p) || small_signal::reversible_dispersive(t)},
                  {"interpolation", "PCHIP in ln f of the real and of the imaginary part, linear in the static |B| "
                                    "between columns; held constant beyond the last column"},
                  {"tensor", "reciprocal: mu_t (I - e e^T) + mu_p e e^T; no gyrotropic (Polder) term"}};
      if (toroidal_ignored.count(name)) {
        ss[name]["toroidal_bias_ignored"] = true;
        warnings.push_back(strcat("full wave: the object law of '", name, "' carries both a poloidal and a toroidal "
                                  "static field; its full-wave tensor follows the poloidal field only, as the static "
                                  "solve does (the toroidal bias is ignored: an approximation)"));
      }
    }
    if (!ss.empty()) out["small_signal"] = ss;
  }

  // ------------------------------------------------------------ frequency sweep
  const double Psi_mqs = R["coupling"].value("Psi_SI_H_T_m2", 0.0), L_mqs = R["coupling"].value("L_p_H", 0.0);
  // the TM sums of the MQS field at angular frequency w: m_src, a_vec and a_bg_vec with the object laws' full-wave
  // permeability (TmObjPt), the changes of L_p (dL), of Psi_MQS (dPsi) and of the background's part (dPsi_bg), per
  // radian, and the permeability at each object-law point
  struct TmSums {
    std::vector<cplx> src, av, abv, mu;
    cplx dL = 0, dPsi = 0, dPsi_bg = 0;
  };
  auto tm_sums = [&](double w) {
    TmSums t;
    t.src.assign(m_src.begin(), m_src.end());
    t.av.assign(a_vec.begin(), a_vec.end());
    t.abv.assign(a_bg_vec.begin(), a_bg_vec.end());
    t.mu.resize(tm_obj.size());
    for (size_t k = 0; k < tm_obj.size(); ++k) {
      const TmObjPt& p = tm_obj[k];
      t.mu[k] = fw_tm_->roles()[p.e].mass_at(w, p.e, p.pe);
      const cplx dm = (t.mu[k] - p.mu_pick) * p.pe.r * p.pe.w;
      t.dL += dm * p.h * p.h;
      t.dPsi += dm * p.A * p.h;
      t.dPsi_bg += dm * p.Ab * p.h;
      const auto& dd = sp.edofs(p.e);
      for (size_t i = 0; i < dd.size(); ++i) {
        t.src[dd[i]] += dm * p.h * p.pe.N[i];
        t.av[dd[i]] += dm * p.A * p.pe.N[i];
        if (!t.abv.empty()) t.abv[dd[i]] += dm * p.Ab * p.pe.N[i];
      }
    }
    return t;
  };
  if (!fw.frequencies.empty()) {
    out["family"] = driven == "TE" ? "TE0 (azimuthal E; azimuthal readout current)"
                                   : "TM0 (azimuthal H; poloidal readout current)";
    json sweep = json::array();
    bool capacitive = false;
    // the flux constraint's work above this share of the input power is reported as a warning (it is a
    // discretization residual: 3e-5 .. 7e-5 of the input in a sealed coax with one stub filled)
    constexpr double kConstraintShareWarn = 1e-3;
    double worst_share = 0.0, worst_share_f = 0.0;
    for (double f : fw.frequencies) {
      const double w = 2 * pi * f;
      cplx Z = 0, Psi = 0;
      double Prad = 0;
      json diag;
      std::map<std::string, double> gamma, gamma_mr;
      std::map<std::string, double> loss_g;  // dissipated power per lossy material (W per A^2 amplitude)
      json tail_row;                          // exterior reciprocity term (TM)
      json bg_row;                            // an imposed background's parts of Psi (TM)
      // TM with an object law in a cavity enclosed by conductors: the work of the flux constraint's multipliers,
      // -(pi/omega) Im(u^H C mu), a discretization residual (zero for real weights; complex weights hold mu(omega))
      bool constraint_power = false;
      double Pc = 0.0;
      if (driven == "TE") {
        auto s = fw_te_->solve(w);
        Z = -I1 * w * 2.0 * pi * s.psi[pb];
        // B = curl(u e_phi) of the TE solution at a point of element e (Br, Bz)
        auto te_B = [&](int e, const PointEval& pe, cplx& Br, cplx& Bz) {
          const auto& dd = sp.edofs(e);
          cplx a = 0, dr = 0, dz = 0;
          for (size_t i = 0; i < dd.size(); ++i) {
            a += s.u[dd[i]] * pe.N[i];
            dr += s.u[dd[i]] * pe.dN[2 * i];
            dz += s.u[dd[i]] * pe.dN[2 * i + 1];
          }
          Br = -dz;
          Bz = dr + (pe.r > 0 ? a / pe.r : dr);
        };
        for (auto& p : spts) {
          cplx Br, Bz;
          te_B(p.e, p.pe, Br, Bz);
          if (p.object) {  // H = nu B with the operator of the solve, its tangential part
            cplx K[3];
            fw_te_->roles()[p.e].stiff_at(w, p.e, p.pe, K);
            const cplx Hr = K[0] * Br + K[1] * Bz, Hz = K[1] * Br + K[2] * Bz;
            const double h2 = std::norm(Hr) + std::norm(Hz) - std::norm(Hr * p.nr + Hz * p.nz);
            gamma[p.body] += p.w * h2;
            gamma_mr[p.body] += p.mr * p.w * h2;
            continue;
          }
          gamma[p.body] += p.w * (std::norm(Br) + std::norm(Bz)) / (p.mu * p.mu);
          gamma_mr[p.body] += p.mr * p.w * (std::norm(Br) + std::norm(Bz)) / (p.mu * p.mu);
        }
        if (h_lab_) {
          PointEval pe;
          for (int e = 0; e < ne; ++e) {
            for (int q = 0; q < tab.nq; ++q) {
              sp.eval(e, tab, q, pe);
              double H, mu;
              h_lab_->field(h_lab_sol_, e, pe, H, mu);
              if (H == 0.0) continue;
              Psi += pe.w * pe.r * mu * H * fw_te_->value(s, e, pe);
            }
          }
          Psi *= 2 * pi;
        }
        Prad = -pi * w * s.dtn_im;
        diag = s.diagnostics;
        for (size_t gi = 0; gi < group_mat.size(); ++gi)  // P = 1/2 omega Im(eps_c) |E|^2, E = i omega A
          loss_g[group_mat[gi]->name] = pi * w * w * w * eps_factor(group_mat[gi], w).imag() * s.group_M[gi];
        // the magnetic loss of object laws: (omega/2) int H^* Im(mu) H dV = -(omega/2) int Im(B^* . nu B) dV
        for (int e = 0; e < ne; ++e) {
          const WaveRole& ro = fw_te_->roles()[e];
          if (!ro.stiff_at || !fw_lossy(e)) continue;
          PointEval pe;
          double P = 0;
          for (int q = 0; q < tab.nq; ++q) {
            sp.eval(e, tab, q, pe);
            cplx Br, Bz, K[3];
            te_B(e, pe, Br, Bz);
            ro.stiff_at(w, e, pe, K);
            P += pe.w * pe.r * (std::conj(Br) * (K[0] * Br + K[1] * Bz) + std::conj(Bz) * (K[1] * Br + K[2] * Bz)).imag();
          }
          loss_g[info[e].mat->name] += -pi * w * P;
        }
      } else {
        TmSums ts = tm_sums(w);
        const std::vector<cplx>&src = ts.src, &av = ts.av, &abv = ts.abv, &mu_obj = ts.mu;
        const cplx dL = ts.dL, dPsi = ts.dPsi, dPsi_bg = ts.dPsi_bg;
        std::vector<cplx> rhs(nd);
        for (int i = 0; i < nd; ++i) rhs[i] = w * w * src[i];
        auto s = fw_tm_->solve(w, rhs);
        for (auto& p : spts) {
          double H, mu;
          h_pick_->field(h_pick_sol_, p.e, p.pe, H, mu);
          const cplx Ht = H / I_pick_ + fw_tm_->value(s, p.e, p.pe);
          gamma[p.body] += p.w * std::norm(Ht);
          gamma_mr[p.body] += p.mr * p.w * std::norm(Ht);
        }
        cplx dl = 0, dp = 0;
        for (int i = 0; i < nd; ++i) {
          dl += src[i] * s.u[i];
          dp += av[i] * s.u[i];
        }
        Z = -I1 * w * (L_mqs + 2 * pi * (dL + dl));  // Z = -i omega (1/I^2) int mu H_MQS . H dV
        Psi = Psi_mqs + 2 * pi * (dPsi + dp);

        if (ext_tail) {
          std::vector<cplx> b_ext(Next + 1, 0.0);
          std::vector<double> Pn;
          for (auto& p : opts) {
            const cplx h = fw_tm_->value(s, p.e, p.pe);
            assoc_legendre_p1(p.x, Next, Pn);
            for (int n = 1; n <= Next; ++n) b_ext[n] += inv_norm(n) * p.c * h * Pn[n];
          }
          const auto J = exterior_radial_integrals(w / units::c, Rb, Next);
          cplx tail = 0;
          for (int n = 1; n <= Next; ++n) tail += a_ext[n] * b_ext[n] * J[n] / inv_norm(n);
          tail *= 2 * pi * mu0;
          Psi += tail;
          tail_row = {{"re", tail.real()}, {"im", tail.imag()}};
          if (bg_ext.N > 0 && !bg_ext.rho.empty()) {
            // the grid background's exterior term: -mu0 sum b_n (G_n + sliver_n) / c_n (G_n with dY_n0/dtheta)
            const auto G = bg_ext.G(w / units::c);
            cplx bg_tail = 0;
            cplx term = 0;
            cplx previous = 0;
            for (int n = 1; n <= Next; ++n) {
              previous = term;
              term = -b_ext[n] * (static_state_factor_ * G[n] + bg_sliver[n]) /
                     std::sqrt((2.0 * n + 1.0) / (4 * pi));
              bg_tail += term;
            }
            // the last two orders: a magnet symmetric about the domain centre has no even orders
            const double last = (std::abs(term) + std::abs(previous)) / std::max(std::abs(bg_tail), 1e-300);
            bg_tail *= mu0;
            Psi += bg_tail;
            bg_row["exterior"] = {{"re", bg_tail.real()}, {"im", bg_tail.imag()}};
            bg_row["exterior_last_order_fraction"] = last;
          }
        }
        if (!a_bg_vec.empty()) {
          // the background's part of the domain integral (included in Psi above): (1/I) int mu A_bg H dV
          cplx db = 0;
          for (int i = 0; i < nd; ++i) db += abv[i] * s.u[i];
          const cplx vol = 2 * pi * (psi_mqs_bg + dPsi_bg + db);
          bg_row["volume"] = {{"re", vol.real()}, {"im", vol.imag()}};
          if (!bg_row.contains("exterior")) bg_row["exterior"] = nullptr;   // no exterior term computed
        }
        Prad = -pi / w * s.dtn_im;
        if (fw_tm_->constraints_at()) {
          constraint_power = true;
          Pc = -pi / w * s.constraint_work.imag();
        }
        diag = s.diagnostics;
        for (size_t gi = 0; gi < group_mat.size(); ++gi)  // P = -(1/2 omega) Im(1/eps_c) |curl H|^2 (curl H_MQS = 0 there)
          loss_g[group_mat[gi]->name] = -pi / w * (1.0 / eps_factor(group_mat[gi], w)).imag() * s.group_K[gi];
        // the magnetic loss of object laws: (omega/2) int Im(mu) |H|^2 dV, H = H_MQS + H'
        for (size_t k = 0; k < tm_obj.size(); ++k) {
          const TmObjPt& p = tm_obj[k];
          if (!fw_lossy(p.e)) continue;
          const cplx Ht = p.h + fw_tm_->value(s, p.e, p.pe);
          loss_g[info[p.e].mat->name] += pi * w * mu_obj[k].imag() * std::norm(Ht) * p.pe.r * p.pe.w;
        }
      }
      double Ploss = 0;
      for (auto& [k, v] : loss_g) Ploss += v;
      const double L = -Z.imag() / w, Rr = Z.real();
      json row = {{"f_Hz", f},
                  {"k_R", w / units::c * Rdev},
                  {"Psi_re", Psi.real()},
                  {"Psi_im", Psi.imag()},
                  {"Psi_abs", std::abs(Psi)},
                  {"Z_re_ohm", Z.real()},
                  {"Z_im_ohm", Z.imag()},
                  {"L_H", L},
                  {"R_rad_ohm", Rr},
                  {"radiated_W", Prad},
                  {"solver", diag}};
      if (Psi_mqs != 0.0) row["Psi_over_MQS"] = std::abs(Psi) / std::fabs(Psi_mqs);
      if (!tail_row.is_null()) row["Psi_exterior"] = tail_row;
      if (!bg_row.is_null()) row["Psi_background"] = bg_row;
      if (L_mqs > 0) row["L_over_MQS"] = L / L_mqs;
      if (L > 0) {
        row["F_SI_T4_H2_m8"] = std::pow(std::abs(Psi), 4) / (L * L);
        if (Rr > 0) row["Q_rad"] = w * L / Rr;
      } else {
        capacitive = true;
      }
      if (!loss_g.empty()) {
        // R = Re Z now contains the radiation and the bulk losses; split it
        json lj = json::object();
        for (auto& [k, v] : loss_g) lj[k] = {{"P_W", v}, {"R_ohm", 2 * v}, {"Q", L > 0 && v > 0 ? w * L / (2 * v) : 0.0}};
        row["bulk_losses"] = lj;
        row["R_rad_ohm"] = 2 * Prad;
        row["R_bulk_ohm"] = 2 * Ploss;
        if (L > 0 && Prad > 0) row["Q_rad"] = w * L / (2 * Prad);
        if (L > 0 && Ploss > 0) row["Q_bulk"] = w * L / (2 * Ploss);
      }
      if (constraint_power) {
        row["constraint_power_W"] = Pc;
        row["constraint_power_note"] = "the work of the multipliers of the enclosed cavities' flux constraints, whose "
                                       "weights hold the object law's complex permeability: a discretization residual, "
                                       "part of the power balance (input = radiated + bulk + this)";
        if (radiation || !loss_g.empty()) {  // its share of the input power 0.5 Re Z, signed (as power_balance_rel)
          const double share = Pc / std::max(0.5 * std::fabs(Z.real()), 1e-300);
          row["constraint_power_share"] = share;
          if (std::fabs(share) > std::max(kConstraintShareWarn, std::fabs(worst_share))) {
            worst_share = share;
            worst_share_f = f;
          }
        }
      }
      {
        const double Pin = 0.5 * Z.real(), Pout = constraint_power ? Prad + Ploss + Pc : Prad + Ploss;
        if (radiation || !loss_g.empty())
          row["power_balance_rel"] = std::fabs(Pin - Pout) / std::max({std::fabs(Pin), std::fabs(Pout), 1e-300});
      }
      if (!gamma.empty()) {
        row["surface_Gamma"] = gamma;
        if (have_rf) {
          // surface resistance at this frequency: R_loss = sum_b R_s,b(f) Gamma_b (perturbative)
          double Rl = 0, TQ = 0;
          for (auto& [b, G] : gamma) {
            const spec::Material* mt = body_mat[b];
            if (!mt || mt->rf.model.empty()) continue;
            const double Rb = mt->rf.Rs(f) * (mt->rf.mr_model.empty() ? G : gamma_mr[b]);
            Rl += Rb;
            if (L > 0 && Rb > 0) TQ += mt->rf.T_K / (w * L / Rb);
          }
          row["R_loss_ohm"] = Rl;
          if (L > 0) {
            if (Rl > 0) row["Q_loss"] = w * L / Rl;
            if (Rl + std::max(Rr, 0.0) > 0) row["Q_total"] = w * L / (Rl + std::max(Rr, 0.0));
            row["T_over_Q_K"] = TQ;
          }
        }
      }
      sweep.push_back(row);
      log(1, strcat("full-wave ", driven, " f = ", f, " Hz: |Psi|/Psi_MQS = ", row.value("Psi_over_MQS", 0.0),
                    ", L/L_MQS = ", row.value("L_over_MQS", 0.0), ", R_rad = ", Rr, " ohm"));
    }
    if (capacitive)
      warnings.push_back("full-wave: the readout is capacitive (L(omega) <= 0) at some frequencies, i.e. above its "
                         "first self-resonance; F and Q_rad are omitted there");
    if (worst_share != 0.0)
      warnings.push_back(strcat("full-wave: the work of the enclosed cavities' flux-constraint multipliers, a "
                                "discretization residual, reaches ", worst_share, " of the input power (",
                                worst_share_f, " Hz; constraint_power_share), above ", kConstraintShareWarn,
                                ": Z_re_ohm holds it and R_bulk_ohm does not; check the result on a finer mesh of the "
                                "cavity"));
    out["sweep"] = sweep;
    // RF field kept for scenes (per readout ampere)
    const double fs = fw.scene_frequency > 0 ? fw.scene_frequency : fw.frequencies.front();
    const double ws = 2 * pi * fs;
    if (driven == "TE") {
      fw_sol_ = std::make_unique<AxiWave::Solution>(fw_te_->solve(ws));
    } else {
      const TmSums ts = tm_sums(ws);
      std::vector<cplx> rhs(nd);
      for (int i = 0; i < nd; ++i) rhs[i] = ws * ws * ts.src[i];
      fw_sol_ = std::make_unique<AxiWave::Solution>(fw_tm_->solve(ws, rhs));
    }
    fw_sol_family_ = driven;
    fw_sol_f_ = fs;
    fw_eps_.assign(ne, 0.0);  // eps_c = eps' (1 + i tan delta + i sigma/(omega eps')): E = (i/omega eps_c) curl H'
    for (int e = 0; e < ne; ++e) fw_eps_[e] = eps[e] * eps_factor(info[e].mat, ws);
    out["scene_frequency_Hz"] = fs;
  }

  // ------------------------------------------------------------ eigenmodes (closed sphere)
  if (fw.modes > 0) {
    json eig = json::object();
    const double w_target = 2 * pi * fw.target_f_Hz;
    // cavity: static field B0 for the form factor (poloidal field incl. background; toroidal field)
    double B_ref = 0;
    bool B0_negligible = false, Bref_negligible = false;
    std::vector<double> B2_cav;  // int |B0|^2 dV over the cavity (index 0)
    std::vector<std::array<double, 3>> B0q;  // (B_r, B_z, B_phi) of the static field at cavity quadrature points
    std::vector<std::array<double, 3>> B0s;  // the same B0 at the wall surface points spts (flux_flow walls only)
    double B0_scale = 0;                     // max |B0| over the design
    std::map<std::string, const spec::Material*> reg_mat;
    for (int e = 0; e < ne; ++e) reg_mat[info[e].region] = info[e].mat;
    std::unique_ptr<AxiModel> aux;  // static solve with the superconducting cavity walls transparent
    if (cav.enabled) {
      // "applied" B0: superconducting regions and sheets that bound the cavity do not expel the magnet field (a
      // haloscope cavity sits far above Hc1 in the mixed state, or is a thin film); they are re-solved as
      // `conductor` (transparent to static fields) in an auxiliary static problem on the same mesh.
      std::set<std::string> sc_regs, sc_curves;
      if (cav.B0_field == "applied") {
        for (int e = 0; e < ne; ++e) {
          if (!in_cav[e]) continue;
          for (auto [n, f] : sp.nbr[e]) {
            if (n >= 0 && is_sc(info[n])) sc_regs.insert(info[n].region);
            if (is_sheet_face(f))
              for (auto& c : d_.curves)
                if (mb_.attr_of_curve.at(c.name) == sp.face_bdr_attr[f] &&
                    d_.materials.at(c.material).kind == spec::MaterialKind::Superconductor)
                  sc_curves.insert(c.name);
          }
        }
      }
      if (!sc_regs.empty() || !sc_curves.empty()) {
        spec::Design d2 = d_;
        auto transparent = [&](const std::string& mat) {
          const std::string nm = "__cavity_wall_transparent__" + mat;
          if (!d2.materials.count(nm)) {
            spec::Material m2 = d2.materials.at(mat);
            m2.name = nm;
            m2.kind = spec::MaterialKind::Conductor;
            d2.materials[nm] = m2;
          }
          return nm;
        };
        for (auto& rg : d2.regions)
          if (sc_regs.count(rg.name)) rg.material = transparent(rg.material);
        for (auto& c : d2.curves)
          if (sc_curves.count(c.name)) c.material = transparent(c.material);
        d2.superconductors.erase(std::remove_if(d2.superconductors.begin(), d2.superconductors.end(),
                                                [&](const spec::Superconductor& x) {
                                                  return sc_regs.count(x.body) || sc_curves.count(x.body);
                                                }),
                                 d2.superconductors.end());
        d2.fullwave.enabled = false;
        d2.fullwave.modes = 0;
        d2.cavity.enabled = false;
        d2.hts.enabled = false;
        d2.mechanics.enabled = false;
        d2.thermal.enabled = false;
        d2.electrostatics.enabled = false;
        d2.pickup.reset();
        MeshBundle mb2;
        mb2.mesh = std::make_unique<mfem::Mesh>(*mb_.mesh);
        mb2.region_of_attr = mb_.region_of_attr;
        mb2.attr_of_region = mb_.attr_of_region;
        mb2.attr_of_curve = mb_.attr_of_curve;
        mb2.domain_radius = mb_.domain_radius;
        mb2.domain_center_z = mb_.domain_center_z;
        mb2.device_radius = mb_.device_radius;
        mb2.info = mb_.info;
        aux = std::make_unique<AxiModel>(d2);
        aux->set_mesh(std::move(mb2), sp.order);
        SolveOptions so = o;
        so.verbose = 0;
        so.minimal_post = true;
        so.winding_self_force = false;
        const int saved = log_level();
        log_level() = 0;
        try {
          aux->solve(so);
        } catch (...) {
          log_level() = saved;
          throw;
        }
        log_level() = saved;
        std::vector<std::string> names(sc_regs.begin(), sc_regs.end());
        names.insert(names.end(), sc_curves.begin(), sc_curves.end());
        cav_json["B0_transparent_walls"] = names;
      }
      cav_json["B0_field"] = cav.B0_field;
      auto B0_at = [&](int e, const PointEval& pe) { return aux ? aux->eval_pe(e, pe) : eval_pe(e, pe); };
      auto mag = [](const Sample& x) { return std::sqrt(x.Br * x.Br + x.Bz * x.Bz + x.Bphi * x.Bphi); };
      double B2 = 0, Bmax_cav = 0, Bscale = 0;
      PointEval pe;
      B0q.assign(static_cast<size_t>(ne) * tab.nq, {0.0, 0.0, 0.0});
      for (int e = 0; e < ne; ++e) {
        for (int q = 0; q < tab.nq; ++q) {
          sp.eval(e, tab, q, pe);
          Sample sm = B0_at(e, pe);
          Bscale = std::max(Bscale, mag(sm));  // field scale of the whole design (background, windings)
          if (!in_cav[e]) continue;
          Bmax_cav = std::max(Bmax_cav, mag(sm));
          B0q[static_cast<size_t>(e) * tab.nq + q] = {sm.Br, sm.Bz, sm.Bphi};
          B2 += 2 * pi * pe.w * pe.r * (sm.Br * sm.Br + sm.Bz * sm.Bz + sm.Bphi * sm.Bphi);
        }
      }
      B2_cav.push_back(B2);
      B0_scale = Bscale;
      // B0 at the wall points of flux_flow walls: vortex density |B0| and orientation sin^2(J, B0) (wall losses)
      B0s.assign(spts.size(), {0.0, 0.0, 0.0});
      for (size_t i = 0; i < spts.size(); ++i) {
        const spec::Material* bm = body_mat[spts[i].body];
        if (!bm || !bm->rf.flux_flow) continue;
        const Sample sm = B0_at(spts[i].e, spts[i].pe);
        B0s[i] = {sm.Br, sm.Bz, sm.Bphi};
      }
      const double B0_rms = V_cav > 0 ? std::sqrt(B2 / V_cav) : 0.0;
      // Default normalisation: the volume rms of B0 over the cavity, B_ref^2 V = int |B0|^2 dV (then C = C_rms
      // and C does not depend on which point selects the cavity); explicit B_ref_point: |B0| there.
      if (cav.B_ref_point) {
        const spec::Vec2 pref = *cav.B_ref_point;
        int er = -1;
        PointEval per;
        locate(pref, er, per);
        AXMP_REQUIRE(er >= 0, strcat("cavity.form_factor.B_ref_point (", pref.r, ", ", pref.z, ") lies outside the mesh"),
                    "/cavity/form_factor/B_ref_point", "Give a point inside the meshed domain.");
        B_ref = mag(B0_at(er, per));
        cav_json["B_ref"] = "point";
        cav_json["B_ref_point"] = {pref.r, pref.z};
        if (B0_rms > 0) cav_json["B_ref_over_B0_rms"] = B_ref / B0_rms;
      } else {
        B_ref = B0_rms;
        cav_json["B_ref"] = "volume rms of B0 over the cavity";
      }
      cav_json["B_ref_T"] = B_ref;
      cav_json["B0_rms_T"] = B0_rms;
      cav_json["B0_max_cavity_T"] = Bmax_cav;
      cav_json["B0_max_design_T"] = Bscale;
      // B0 negligible against the field scale of the design: C would be round-off (e.g. a closed superconducting
      // cavity expelling the field with B0 = "static")
      const double tiny = 1e-6 * Bscale;
      B0_negligible = !(B0_rms > tiny);
      Bref_negligible = !(B_ref > tiny);
      cav_json["B0_negligible"] = B0_negligible;
      if (!(Bscale > 0)) {
        warnings.push_back("cavity: the static field B0 is zero everywhere, so the form factor C is not reported "
                           "(give a background field or windings)");
      } else if (B0_negligible) {
        warnings.push_back(strcat("cavity: the static field in the cavity is negligible (rms ", B0_rms, " T against ",
                                  Bscale, " T in the design", cav.B0_field == "static" ? "; closed superconducting "
                                  "walls expel it with cavity.form_factor.B0 = \"static\"" : "",
                                  "), so C and C_rms would be round-off and are not reported"));
      } else if (Bref_negligible) {
        warnings.push_back(strcat("cavity: |B0| at cavity.form_factor.B_ref_point is ", B_ref, " T (negligible against ",
                                  Bscale, " T in the design), so C is not reported (C_rms is)"));
      }
    }
    for (auto& fam : fams) {
      AxiWave& wv = fam == "TE" ? *fw_te_ : *fw_tm_;
      json d;
      std::vector<Eigenmode> modes = wv.eigenmodes(fw.modes, d, w_target);
      json list = json::array();
      // TE walls: H_t is a derivative of u = A_phi, so the wall current K_phi = (H x n_out)_phi is recovered from
      // the weak reaction (consistent flux: M_wall k = (K - lambda M) u at the wall DOFs, M_wall = int N_i N_j r dl);
      // the pointwise derivative is kept as a diagnostic (G_ohm_pointwise). The unknowns are per DOF and per side
      // ("fan", see dof_fans): on a conducting sheet with the cavity on both sides each face carries its own current
      // (the net reaction would give K+ + K-, i.e. zero for equal and opposite face currents). The reaction of a fan
      // is summed over its elements only. At a free edge of a sheet the elements of both sides join, so the
      // reaction cannot separate the faces there: those rows use the moment of the pointwise current of each face.
      struct WallKey {
        int d, fan, e;  // e = -1 for clean fans (reaction rows), else the element (pointwise rows)
        bool operator<(const WallKey& o) const { return std::tie(d, fan, e) < std::tie(o.d, o.fan, o.e); }
      };
      std::map<WallKey, int> wkey;
      std::vector<WallKey> wkeys;
      std::map<std::pair<int, int>, int> fan_of;  // (element, DOF) -> fan
      std::map<int, DofFans> wfans;
      std::map<int, std::pair<Eigen::MatrixXd, Eigen::MatrixXd>> emat;  // element (K, M) of clean-fan elements
      std::set<std::string> edge_sheets;  // sheets with a free edge inside the cavity
      Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> mwall;
      const bool te_flux = fam == "TE" && cav.enabled && cav.losses;
      auto spt_ok = [&](const SurfPt& p) { return in_cav[p.e] && !wv.roles()[p.e].master && !wv.roles()[p.e].excluded; };
      auto key_of = [&](int e, int dd) -> WallKey {
        const int k = fan_of.at({e, dd});
        return {dd, k, wfans.at(dd).clean[k] ? -1 : e};
      };
      if (te_flux) {
        std::set<int> wset;
        for (auto& p : spts)
          if (spt_ok(p)) for (int dd : wv.edofs(p.e)) wset.insert(dd);
        wfans = dof_fans(wset, [&](int e) { return in_cav[e] && !wv.roles()[e].master && !wv.roles()[e].excluded; });
        for (auto& [dd, F] : wfans)
          for (size_t k = 0; k < F.fans.size(); ++k)
            for (int e : F.fans[k]) fan_of[{e, dd}] = static_cast<int>(k);
        std::map<WallKey, double> dg;
        double dmax = 0;
        for (auto& p : spts) {
          if (!spt_ok(p)) continue;
          const auto& dd = wv.edofs(p.e);
          for (size_t i = 0; i < dd.size(); ++i)
            dmax = std::max(dmax, dg[key_of(p.e, dd[i])] += p.w * p.pe.N[i] * p.pe.N[i]);
        }
        for (auto& [k, v] : dg)
          if (v > 1e-10 * dmax) {
            wkey[k] = static_cast<int>(wkeys.size());
            wkeys.push_back(k);
            if (k.e >= 0) {
              for (auto& p : spts)
                if (p.e == k.e && spt_ok(p)) edge_sheets.insert(p.body);
            } else {
              for (int e : wfans.at(k.d).fans[k.fan])
                if (!emat.count(e)) wv.element_matrices(e, emat[e].first, emat[e].second);
            }
          }
        std::vector<Eigen::Triplet<double>> tr;
        for (auto& p : spts) {
          if (!spt_ok(p)) continue;
          const auto& dd = wv.edofs(p.e);
          for (size_t i = 0; i < dd.size(); ++i) {
            auto ii = wkey.find(key_of(p.e, dd[i]));
            if (ii == wkey.end()) continue;
            for (size_t j = 0; j < dd.size(); ++j) {
              auto jj = wkey.find(key_of(p.e, dd[j]));
              if (jj != wkey.end()) tr.emplace_back(ii->second, jj->second, p.w / (2 * pi) * p.pe.N[i] * p.pe.N[j]);
            }
          }
        }
        Eigen::SparseMatrix<double> Mw(wkeys.size(), wkeys.size());
        Mw.setFromTriplets(tr.begin(), tr.end());
        if (!wkeys.empty()) {
          mwall.compute(Mw);
          AXMP_REQUIRE(mwall.info() == Eigen::Success, "internal: the cavity wall mass matrix could not be factorized");
        }
        if (!edge_sheets.empty()) {
          std::string names;
          for (auto& n : edge_sheets) names += (names.empty() ? "" : ", ") + n;
          warnings.push_back("cavity: the conducting sheet(s) " + names + " end inside the cavity (free edge). The TE "
                             "wall loss of a zero-thickness edge diverges logarithmically under mesh refinement "
                             "wherever the mode's field does not vanish at the edge, so G and Q of such modes are "
                             "mesh dependent; model the iris as a thin region with a finite edge for converged losses");
          cav_json["sheets_with_free_edge"] = edge_sheets;
        }
      }
      std::set<std::string> lossless_fam;  // walls without rf data (not cavity.allow_lossless_walls)
      bool q0_omitted = false;             // Q0 omitted: no wall rf data, dielectric loss only
      std::set<std::string> flux_flow_walls;  // walls whose R_s has a flux_flow term
      std::set<std::string> ff_nodir;         // flux_flow walls with points where B0 = 0 (orientation factor 1)
      std::map<std::string, std::string> rs_warn;  // RFLoss::warnings by material/key (text of the last mode)
      for (auto& m : modes) {
        // energy by region: electric (TE: eps |A|^2) or magnetic (TM: mu |H|^2); equal totals at resonance
        std::map<std::string, double> en;
        double tot = 0;
        // cavity integrals (per radian): overlap int E.B0, int eps_r |E|^2, electric energy per region,
        // magnetic int mu |H|^2, with E in units of the eigenvector (any common factor cancels)
        double I_EB = 0, I_EE = 0, I_HH = 0;
        std::map<std::string, double> we_reg;
        PointEval pe;
        for (int e = 0; e < ne; ++e) {
          const WaveRole& ro = wv.roles()[e];
          if (ro.master || ro.excluded) continue;
          const auto& dd = wv.edofs(e);
          const double eps_r = eps[e] / eps0;
          for (int q = 0; q < tab.nq; ++q) {
            sp.eval(e, tab, q, pe);
            const double v = wv.value(m.x, e, pe);
            const double be = ro.beta_at ? ro.beta_at(e, pe) : ro.beta;
            const double x = be * v * v * pe.r * pe.w;
            en[info[e].region] += x;
            tot += x;
            if (!cav.enabled) continue;
            double dr = 0, dz = 0;
            for (size_t i = 0; i < dd.size(); ++i) {
              dr += m.x[dd[i]] * pe.dN[2 * i];
              dz += m.x[dd[i]] * pe.dN[2 * i + 1];
            }
            const double cbr = -dz, cbz = dr + (pe.r > 0 ? v / pe.r : dr);  // curl(u phi^) = (B_r, B_z)
            const double al = ro.alpha_at ? ro.alpha_at(e, pe) : ro.alpha;
            const auto& s0 = B0q[static_cast<size_t>(e) * tab.nq + q];
            const double wr = pe.w * pe.r;
            double ee;
            if (fam == "TM") {  // u = H_phi; E = (i/omega)(1/eps) curl(u phi^): E ~ (cbr, cbz)/eps_r
              const double er_ = cbr / eps_r, ez_ = cbz / eps_r;
              I_EB += wr * (er_ * s0[0] + ez_ * s0[1]);
              ee = wr * eps_r * (er_ * er_ + ez_ * ez_);
              I_HH += x;  // mu |H|^2
            } else {  // u = A_phi; E_phi = i omega u; B = curl(u phi^), mu |H|^2 = |B|^2 / mu
              I_EB += wr * v * s0[2];
              ee = wr * eps_r * v * v;
              I_HH += wr * al * (cbr * cbr + cbz * cbz);
            }
            I_EE += ee;
            we_reg[info[e].region] += ee;
          }
        }
        std::vector<std::pair<double, std::string>> v;
        for (auto& [k, x] : en) v.push_back({x / std::max(tot, 1e-300), k});
        std::sort(v.rbegin(), v.rend());
        json fr = json::object();
        for (size_t i = 0; i < v.size() && i < 3; ++i) fr[v[i].second] = v[i].first;
        json row = {{"f_Hz", m.f_Hz}, {"k_R", m.omega / units::c * Rdev}, {"residual", m.residual},
                    {"residual_true", m.residual_true}, {"energy_fraction", fr}};
        if (cav.enabled) {
          // ---- form factor C = |int E.B0 dV|^2 / (B_ref^2 V int eps_r |E|^2 dV)
          const double OEB = 2 * pi * I_EB, OEE = 2 * pi * I_EE;
          json ff = {{"V_m3", V_cav},
                     {"overlap_EB_T_m32", std::fabs(OEB) / std::sqrt(std::max(OEE, 1e-300))},
                     {"B_ref_T", B_ref},
                     {"note", "C = |int E.B0 dV|^2 / (B_ref^2 V int eps_r |E|^2 dV), V = cavity volume (conductors "
                              "excluded), B_ref = cavity rms of B0 unless form_factor.B_ref_point is given; C_rms "
                              "uses int |B0|^2 dV in place of B_ref^2 V"}};
          if (!B0_negligible && !Bref_negligible) ff["C"] = OEB * OEB / (B_ref * B_ref * V_cav * OEE);
          if (!B0_negligible) ff["C_rms"] = OEB * OEB / (B2_cav[0] * OEE);
          row["form_factor"] = ff;
          // ---- losses: dielectric (tan delta + sigma/(omega eps')) and walls (perturbative R_s)
          if (cav.losses) {
            json lj = json::object();
            double inv_Qd = 0;
            json dl = json::object();
            for (auto& [rg, we] : we_reg) {
              const spec::Material* mt = reg_mat.at(rg);
              const double td = mt->tan_delta + (m.omega > 0 ? mt->sigma_S_m / (m.omega * eps0 * mt->eps_r) : 0.0);
              if (!(td > 0)) continue;
              const double fr_e = we / std::max(I_EE, 1e-300);
              inv_Qd += td * fr_e;
              dl[rg] = {{"tan_delta_eff", td}, {"electric_energy_fraction", fr_e}, {"Q", 1.0 / (td * fr_e)}};
            }
            // wall: Gamma_b = oint_b |H_t|^2 dA (per eigenvector units^2), G_b = omega int mu |H|^2 / Gamma_b
            std::map<std::string, double> gam, gam_mr, gam_pt;
            // flux_flow walls: oint |H_t|^2 dR_ff(B0, s) dA with the orientation factor s = sin^2(J_rf, B0), the same
            // with s = 1, and oint |H_t|^2 s dA
            std::map<std::string, double> gam_ff, gam_ff_perp, gam_ff_s;
            Eigen::VectorXd kw;
            // pointwise tangential field of a TE surface point: B = curl(u phi^) in its element; K_phi =
            // (H x n_out)_phi = H_z n_r - H_r n_z (signed, as the reaction), and |H_t|^2
            auto te_point = [&](const SurfPt& p, double& Kphi, double& ht2p) {
              const auto& dd = wv.edofs(p.e);
              double dr = 0, dz = 0;
              for (size_t i = 0; i < dd.size(); ++i) {
                dr += m.x[dd[i]] * p.pe.dN[2 * i];
                dz += m.x[dd[i]] * p.pe.dN[2 * i + 1];
              }
              const double val = wv.value(m.x, p.e, p.pe);
              const double br = -dz, bz = dr + (p.pe.r > 0 ? val / p.pe.r : dr);
              const double bn = br * p.nr + bz * p.nz, btr = br - bn * p.nr, btz = bz - bn * p.nz;
              ht2p = (btr * btr + btz * btz) / (p.mu * p.mu);
              Kphi = (bz * p.nr - br * p.nz) / p.mu;
            };
            if (te_flux && !wkeys.empty()) {
              const double lam = m.omega * m.omega;
              Eigen::VectorXd b = Eigen::VectorXd::Zero(static_cast<long>(wkeys.size()));
              std::map<int, Eigen::VectorXd> erx;  // (K_e - lambda M_e) u_e of clean-fan elements
              for (auto& [e, KM] : emat) {
                const auto& dd = wv.edofs(e);
                Eigen::VectorXd ue(static_cast<long>(dd.size()));
                for (size_t i = 0; i < dd.size(); ++i) ue(static_cast<long>(i)) = m.x[dd[i]];
                erx[e] = KM.first * ue - lam * (KM.second * ue);
              }
              for (size_t k = 0; k < wkeys.size(); ++k) {
                const WallKey& wk = wkeys[k];
                if (wk.e >= 0) continue;
                for (int e : wfans.at(wk.d).fans[wk.fan]) {
                  const auto& dd = wv.edofs(e);
                  for (size_t i = 0; i < dd.size(); ++i)
                    if (dd[i] == wk.d) b(static_cast<long>(k)) += erx.at(e)(static_cast<long>(i));
                }
              }
              for (auto& p : spts) {  // free sheet edges: moments of the pointwise current of each face
                if (!spt_ok(p)) continue;
                const auto& dd = wv.edofs(p.e);
                double Kp = 0, h2 = 0;
                bool done = false;
                for (size_t i = 0; i < dd.size(); ++i) {
                  auto it = wkey.find(key_of(p.e, dd[i]));
                  if (it == wkey.end() || it->first.e < 0) continue;
                  if (!done) {
                    te_point(p, Kp, h2);
                    done = true;
                  }
                  b(it->second) += p.w / (2 * pi) * Kp * p.pe.N[i];
                }
              }
              kw = mwall.solve(b);
            }
            for (size_t ip = 0; ip < spts.size(); ++ip) {
              const SurfPt& p = spts[ip];
              const WaveRole& ro = wv.roles()[p.e];
              if (!in_cav[p.e] || ro.master || ro.excluded) continue;
              double ht2;
              const double val = wv.value(m.x, p.e, p.pe);
              if (fam == "TM") {
                ht2 = val * val;  // H_phi is tangential to every wall
              } else {
                double Kp;
                te_point(p, Kp, ht2);
                gam_pt[p.body] += p.w * ht2;
                if (kw.size() > 0) {
                  const auto& dd = wv.edofs(p.e);
                  double K = 0;
                  for (size_t i = 0; i < dd.size(); ++i) {
                    auto it = wkey.find(key_of(p.e, dd[i]));
                    if (it != wkey.end()) K += kw(it->second) * p.pe.N[i];
                  }
                  ht2 = K * K;
                }
              }
              gam[p.body] += p.w * ht2;
              gam_mr[p.body] += p.mr * p.w * ht2;
              const spec::Material* fm = body_mat[p.body];
              if (fm && fm->rf.flux_flow) {
                // vortices along B0; RF wall current along n x H: TM (H = H_phi) in the (r, z) plane, perpendicular
                // to phi and n, i.e. (-n_z, n_r); TE azimuthal. Lorentz drive ~ |J x B0|: s = 1 - (J.B0)^2/|B0|^2
                const auto& b0 = B0s[ip];
                const double Bm = std::sqrt(b0[0] * b0[0] + b0[1] * b0[1] + b0[2] * b0[2]);
                const double Bv = fm->rf.ff_B_local() ? Bm : std::fabs(fm->rf.ff_B);
                AXMP_REQUIRE(Bv < fm->rf.ff_Bc2,
                            strcat("flux_flow wall '", p.body, "': static field ", Bv, " T at (r, z) = (", p.pe.r, ", ",
                                   p.pe.z, ") is above Bc2_T = ", fm->rf.ff_Bc2, " T (the wall would be normal)"),
                            "/materials/" + fm->name + "/rf/flux_flow", "Use a normal-metal rf model for this wall.");
                double sf;
                if (fm->rf.ff_orientation >= 0) {
                  sf = fm->rf.ff_orientation;
                } else if (Bm > 1e-9 * B0_scale && Bm > 0) {
                  const double jb = fam == "TM" ? (-p.nz * b0[0] + p.nr * b0[1]) : b0[2];
                  sf = std::clamp(1 - jb * jb / (Bm * Bm), 0.0, 1.0);
                } else {
                  sf = 1;  // no static field at this point: direction undefined, upper bound
                  ff_nodir.insert(p.body);
                }
                const double wh = p.w * ht2;
                gam_ff[p.body] += wh * fm->rf.Rs_flux_flow(m.f_Hz, Bv, sf);
                gam_ff_perp[p.body] += wh * fm->rf.Rs_flux_flow(m.f_Hz, Bv, 1.0);
                gam_ff_s[p.body] += wh * sf;
              }
            }
            const double WH = 2 * pi * I_HH;  // int mu |H|^2 dV
            {
              // peak wall fields at the wall quadrature points, the definition of the 3D cavity solver
              // (model3d_fullwave.cpp "peak_wall_fields", same keys): the largest normal |E| and tangential |B| over the
              // Gauss points of the wall faces (never at mesh vertices), evaluated in the cavity element; B_rms over
              // the cavity volume with mu_r = 1. E_t_max (should vanish on a PEC wall; TM: a natural boundary
              // condition here, so only weakly) is a diagnostic.
              double pE = 0, pB = 0, pEt = 0, xE[2] = {0, 0}, xB[2] = {0, 0};
              int npts = 0;
              std::map<std::pair<int, int>, std::array<double, 3>> facc;  // (face, element) -> (A, int E_n^2, int B_t^2)
              for (const SurfPt& p : spts) {
                const WaveRole& ro = wv.roles()[p.e];
                if (!in_cav[p.e] || ro.master || ro.excluded) continue;
                const auto& dd = wv.edofs(p.e);
                double dr = 0, dz = 0;
                for (size_t i = 0; i < dd.size(); ++i) {
                  dr += m.x[dd[i]] * p.pe.dN[2 * i];
                  dz += m.x[dd[i]] * p.pe.dN[2 * i + 1];
                }
                const double val = wv.value(m.x, p.e, p.pe);
                const double cbr = -dz, cbz = dr + (p.pe.r > 0 ? val / p.pe.r : dr);  // curl(u phi^)
                double En, Et, Bt;
                if (fam == "TM") {  // u = H_phi: E = curl(u phi^)/(omega eps), B = mu0 u (tangential)
                  const double er = cbr / (m.omega * eps[p.e]), ez = cbz / (m.omega * eps[p.e]);
                  En = std::fabs(er * p.nr + ez * p.nz);
                  Et = std::fabs(-er * p.nz + ez * p.nr);
                  Bt = mu0 * std::fabs(val);
                } else {  // u = A_phi: E_phi = omega u (tangential), B = curl(u phi^)
                  En = 0;
                  Et = m.omega * std::fabs(val);
                  const double bn = cbr * p.nr + cbz * p.nz;
                  Bt = std::sqrt(std::max(0.0, cbr * cbr + cbz * cbz - bn * bn));
                }
                if (En > pE) { pE = En; xE[0] = p.pe.r; xE[1] = p.pe.z; }
                if (Bt > pB) { pB = Bt; xB[0] = p.pe.r; xB[1] = p.pe.z; }
                pEt = std::max(pEt, Et);
                ++npts;
                auto& fa = facc[{p.f, p.e}];
                fa[0] += p.w;
                fa[1] += p.w * En * En;
                fa[2] += p.w * Bt * Bt;
              }
              double pEf = 0, pBf = 0;
              for (auto& [k, fa] : facc)
                if (fa[0] > 0) {
                  pEf = std::max(pEf, std::sqrt(fa[1] / fa[0]));
                  pBf = std::max(pBf, std::sqrt(fa[2] / fa[0]));
                }
              const double Brms = V_cav > 0 ? std::sqrt(mu0 * std::max(WH, 0.0) / V_cav) : 0.0;
              json pw = {{"E_max", pE}, {"B_t_max", pB}, {"E_t_max", pEt}, {"B_rms", Brms}, {"E_max_face_rms", pEf},
                         {"B_t_max_face_rms", pBf}, {"E_max_at_rz", {xE[0], xE[1]}}, {"B_t_max_at_rz", {xB[0], xB[1]}},
                         {"n_points", npts},
                         {"note", "largest normal |E| and tangential |B| over the wall quadrature points (Gauss points of "
                                  "the wall faces, evaluated in the cavity element; the 3D cavity's definition), in the "
                                  "units of the eigenvector (ratios are what matter); B_rms over the cavity volume, mu_r = 1; "
                                  "*_face_rms: largest face rms; E_t_max: largest tangential |E| (0 on a PEC wall in the "
                                  "limit; a resolution diagnostic). cEpk_over_Brms = E_max/(c B_rms)"}};
              if (Brms > 0 && npts > 0) {  // no wall points (a cavity closed by the domain boundary): no ratios
                pw["Bpk_over_Brms"] = pB / Brms;
                pw["cEpk_over_Brms"] = pE / (units::c * Brms);
                pw["Bpk_face_rms_over_Brms"] = pBf / Brms;
                pw["cEpk_face_rms_over_Brms"] = pEf / (units::c * Brms);
                pw["cEt_max_over_Brms"] = pEt / (units::c * Brms);
              }
              row["peak_wall_fields"] = pw;
            }
            double inv_Qw = 0, gsum = 0, TQ = 0;
            bool any_rf = false, rs_missing = false;
            std::vector<std::string> lossless;
            json bj = json::object();
            for (auto& [b, G] : gam) {
              gsum += G;
              json e = {{"G_ohm", m.omega * WH / std::max(G, 1e-300)}};
              if (gam_pt.count(b)) e["G_ohm_pointwise"] = m.omega * WH / std::max(gam_pt[b], 1e-300);
              const spec::Material* mt = body_mat[b];
              double Rs0 = 0;
              bool miss = false;
              if (mt && !mt->rf.model.empty()) {
                try {
                  Rs0 = mt->rf.Rs_base(m.f_Hz);
                  for (auto& [k, t] : mt->rf.warnings(m.f_Hz)) rs_warn[mt->rf.owner + "/" + k] = t;
                } catch (const std::exception& ex) {  // e.g. outside an rf table: no Q for this mode
                  e["note"] = std::string("R_s not available: ") + ex.what();
                  rs_missing = miss = true;
                }
              }
              const bool ffw = mt && mt->rf.flux_flow && !miss;
              // additive vortex term, |H_t|^2-weighted over the wall with the local B0 and orientation
              const double Rff = ffw ? gam_ff[b] / std::max(G, 1e-300) : 0.0;
              const double Rs = Rs0 * (mt && !mt->rf.mr_model.empty() ? gam_mr[b] / std::max(G, 1e-300) : 1.0) + Rff;
              if (Rs > 0) {
                const double Qb = m.omega * WH / std::max(Rs * G, 1e-300);
                e["Rs_ohm"] = Rs;
                e["Rs_model"] = mt->rf.model;
                if (ffw) {  // order-of-magnitude model, reported separately
                  e["Rs_flux_flow_ohm"] = Rff;
                  e["Rs_flux_flow_perpendicular_ohm"] = gam_ff_perp[b] / std::max(G, 1e-300);
                  e["flux_flow_orientation_factor"] = gam_ff_s[b] / std::max(G, 1e-300);
                  flux_flow_walls.insert(b);
                }
                e["Q"] = Qb;
                e["T_K"] = mt->rf.T_K;
                inv_Qw += 1.0 / Qb;
                TQ += mt->rf.T_K / Qb;
                any_rf = true;
              } else if (!miss) {
                e["note"] = cav.allow_lossless_walls ? "no rf data: lossless (cavity.allow_lossless_walls)"
                                                     : "no rf data: lossless";
                lossless.push_back(b);
              }
              bj[b] = e;
            }
            if (!lossless.empty()) {
              // Q_wall and Q0 then cover only the walls with rf data (warned unless allowed; as in 3D and xsec)
              lj["lossless_walls"] = lossless;
              if (!cav.allow_lossless_walls) for (auto& b : lossless) lossless_fam.insert(b);
            }
            if (cav.allow_lossless_walls) lj["walls_lossless_by_request"] = !lossless.empty();
            if (any_rf)
              for (auto it = bj.begin(); it != bj.end(); ++it)
                if (it->contains("Q")) (*it)["P_frac"] = (1.0 / (*it)["Q"].get<double>()) / inv_Qw;
            lj["walls"] = bj;
            if (gsum > 0) lj["G_ohm"] = m.omega * WH / gsum;
            if (any_rf && !rs_missing) {
              lj["Q_wall"] = 1.0 / inv_Qw;
              lj["T_over_Q_K"] = TQ;
            }
            if (!dl.empty()) {
              lj["dielectric"] = dl;
              lj["Q_dielectric"] = 1.0 / inv_Qd;
            }
            if (rs_missing) {
              warnings.push_back(strcat("cavity: ", fam, " mode at ", m.f_Hz, " Hz has walls without R_s at that "
                                        "frequency (see losses.walls); Q_wall and Q0 are not reported for it"));
            } else if (any_rf || (inv_Qd > 0 && cav.allow_lossless_walls)) {
              // Q0 needs every wall's loss: with no wall rf data at all it would be Q_dielectric alone, reported
              // only when lossless walls are explicitly allowed
              lj["Q0"] = 1.0 / (inv_Qw + inv_Qd);
            } else if (inv_Qd > 0) {
              q0_omitted = true;
            }
            lj["note"] = "Q0 = omega U / P; walls: perturbative R_s(f) with H_t of the lossless mode, G_ohm = Q R_s "
                         "(geometry factor; the total G_ohm assumes one R_s on all walls)";
            row["losses"] = lj;
          }
        }
        list.push_back(row);
      }
      for (auto& [k, t] : rs_warn) warnings.push_back("cavity: " + t);
      if (!flux_flow_walls.empty()) {
        std::string names;
        for (auto& n : flux_flow_walls) names += (names.empty() ? "" : ", ") + n;
        warnings.push_back(strcat("cavity: the R_s of walls ", names, " includes a flux_flow (vortex) term "
                                  "(Rs_flux_flow_ohm): an order-of-magnitude model with large uncertainty, weighted "
                                  "per wall point by |H_t|^2 and the orientation factor sin^2(J_rf, B0) (B0 = the "
                                  "form-factor static field; Rs_flux_flow_perpendicular_ohm: without it). Current "
                                  "parallel to the vortices is assumed lossless; misalignment, roughness and vortex "
                                  "tilt make it lossy in practice (docs/physics/surface_resistance.md Sec. 4)"));
      }
      if (!ff_nodir.empty()) {
        std::string names;
        for (auto& n : ff_nodir) names += (names.empty() ? "" : ", ") + n;
        warnings.push_back("cavity: flux_flow walls " + names + " have points where the static field vanishes; the "
                           "orientation factor is set to 1 there");
      }
      if (!lossless_fam.empty()) {
        std::string names;
        for (auto& n : lossless_fam) names += (names.empty() ? "" : ", ") + n;
        warnings.push_back("cavity: " + fam + " modes: the walls " + names + " have no rf data and are lossless: "
                           "Q_wall, Q0 and P_frac leave out their loss (see losses.lossless_walls and their G_ohm). "
                           "Give them an rf model, or set cavity.allow_lossless_walls if this is intended");
      }
      if (q0_omitted)
        warnings.push_back("cavity: " + fam + " modes: no wall has rf data, so Q0 is not reported (it would be "
                           "Q_dielectric alone); Q_dielectric is. Give the walls an rf model or set "
                           "cavity.allow_lossless_walls");
      if (cav.enabled) fw_modes_[fam] = std::move(modes);  // eigenvectors are kept for the cavity analysis only
      json fj = {{"modes", list}, {"solver", d},
                 {"note", fam == "TE" ? "azimuthal E; closed sphere (A = 0); pickup and slit bodies open"
                                      : "azimuthal H; closed sphere; readout port open; enclosed cavities "
                                        "conserve their toroidal flux (static modes removed)"}};
      if (fw.target_f_Hz > 0) fj["target_f_Hz"] = fw.target_f_Hz;
      if (cav.enabled) fj["note"] = fam == "TE" ? "azimuthal E (TE0np) inside the cavity" : "azimuthal H (TM0np) inside the cavity";
      eig[fam] = fj;
    }
    out["eigenmodes"] = eig;
  }
  if (cav.enabled) out["cavity"] = cav_json;
  out["seconds"] = timer.seconds();
  R["fullwave"] = out;
}

// ---------------------------------------------------------------- critical state (HTS screening currents)
// Time-dependent A-formulation with the E-J power law in the designated regions (hts.hpp).  The static
// and pickup solves above keep the ideal-superconductor model, so this analysis reports what the
// screening currents change: their distribution, the screening-current-induced field (SCIF) at the
// field-of-view points, the trapped flux after a ramp-down, the AC loss per cycle, and Psi recomputed
// with the critical-state field.
void AxiModel::hts_analysis(const SolveOptions& o) {
  const auto& hs = d_.hts;
  if (!hs.enabled) return;
  Timer timer;
  const Space& sp = *sp_;
  const mfem::Mesh& m = sp.mesh;
  const int ne = m.GetNE();
  json& R = results_;
  json& warnings = R["warnings"];
  std::vector<ElemInfo> info = element_info(d_, sp, [this](int a) { return region_name(a); });

  AXMP_REQUIRE(a_lab_ != nullptr,
              "the critical-state analysis needs a poloidal static field (azimuthal winding currents "
              "or a background field)", "/hts",
              "Screening currents in this model are azimuthal; a toroidal static field (poloidal winding) "
              "is not supported.");
  for (auto& w : d_.windings)
    AXMP_REQUIRE(w.type == spec::WindingType::Azimuthal,
                "the critical-state analysis supports azimuthal windings only", "/windings",
                "The screening currents and the field they produce are poloidal (azimuthal currents).");
  for (auto& c : d_.circuits)
    AXMP_REQUIRE(c.kind != spec::Circuit::Kind::Persistent,
                "persistent circuits are not supported in the critical-state analysis yet", "/circuits",
                "Remove the circuit, or drive the design with a prescribed current.");
  for (auto& cv : d_.curves)
    AXMP_REQUIRE(d_.materials.at(cv.material).kind != spec::MaterialKind::Superconductor,
                "zero-thickness superconducting sheets are not supported in the critical-state analysis",
                "/curves", "Model the sheet as a thin region.");

  // ---- materials of the critical-state regions
  hts_laws_.clear();
  std::vector<HTSMaterial> mats;
  std::map<std::string, int> mat_of_region;
  json rj = json::array();
  for (auto& g : hs.regions) {
    const spec::Conductor& c = d_.conductors.at(g.conductor);
    hts_laws_.push_back(make_jc(c));
    HTSMaterial M;
    M.name = g.conductor;
    M.jc = hts_laws_.back().get();
    M.n = c.n_value;
    M.E0 = c.E0;
    M.T_op = c.T_op;
    M.fill = c.fill_factor;
    M.normal_r = c.normal_r;
    M.normal_z = c.normal_z;
    M.e_floor = hs.e_floor;
    mat_of_region[g.region] = static_cast<int>(mats.size());
    double area = 0, rmin = 1e300, rmax = 0, zmin = 1e300, zmax = -1e300;
    for (int e = 0; e < ne; ++e) {
      if (info[e].region != g.region) continue;
      area += element_area(sp, e);
      double rc, zc;
      element_center(sp, e, rc, zc);
      rmin = std::min(rmin, rc); rmax = std::max(rmax, rc);
      zmin = std::min(zmin, zc); zmax = std::max(zmax, zc);
    }
    AXMP_REQUIRE(area > 0, "critical-state region '" + g.region + "' has no elements in the mesh", "/hts/regions");
    rj.push_back({{"region", g.region}, {"conductor", g.conductor}, {"law", M.jc->law()},
                  {"initial", g.initial}, {"n_value", M.n}, {"E0_V_m", M.E0}, {"T_op_K", M.T_op},
                  {"fill_factor", M.fill}, {"area_m2", area},
                  {"Jc_self_field_A_m2", M.Jc_eng(0, 0)},
                  {"r_range_m", {rmin, rmax}}, {"z_range_m", {zmin, zmax}}});
    mats.push_back(M);
  }

  for (auto& g : hs.regions)
    for (auto& sc : d_.superconductors)
      if (sc.body == g.region)
        AXMP_REQUIRE(sc.azimuthal.value == 0.0 && sc.poloidal.value == 0.0 && !sc.azimuthal_slit,
                    "critical-state region '" + g.region + "' also carries an explicit superconductor state",
                    "/superconductors",
                    "The critical-state model replaces the ideal constraints of that body; remove them, or "
                    "drop the region from `hts` to keep the ideal model.");
  // ---- remaining ideal superconductors stay exact masters; the critical-state regions do not
  static const spec::Material vacuum_mat = spec::builtin_materials().at("vacuum");
  std::vector<ElemInfo> info_ideal = info;
  for (int e = 0; e < ne; ++e)
    if (mat_of_region.count(info[e].region)) info_ideal[e].mat = &vacuum_mat;
  std::vector<int> body_of_elem;
  std::map<int, int> body_of_curve;
  auto bodies = find_bodies(sp, mb_, info_ideal, d_, false, body_of_elem, body_of_curve);
  std::vector<Master> masters;
  for (auto& b : bodies) {
    Master mm;
    mm.name = b.names.empty() ? "body" : b.names.front();
    const spec::Superconductor* st = sc_state(d_, b.names);
    spec::Constraint cst = st ? st->azimuthal : spec::Constraint{};
    if (b.on_axis) { mm.fixed = true; mm.psi = 0; }
    else if (cst.kind == spec::Constraint::Kind::Flux) { mm.fixed = true; mm.psi = cst.value / (2 * pi); }
    else mm.current = cst.value;
    masters.push_back(mm);
  }
  const bool fixed_sc_source = std::any_of(masters.begin(), masters.end(), [](const Master& x) {
    return (x.fixed && x.psi != 0.0) || (!x.fixed && x.current != 0.0);
  });
  if (!bodies.empty())
    warnings.push_back(strcat("critical-state analysis: ", bodies.size(),
                              " ideal superconducting body(ies) keep their static constraint at every time "
                              "step (their state is not evolved)"));
  if (fixed_sc_source)
    warnings.push_back("critical-state analysis: an ideal superconductor carries a prescribed nonzero flux or "
                       "net current; that source does not follow the drive waveform and is present already in "
                       "the initial state, so a zero-field-cooled run does not start from a field-free state");
  {
    bool normal = false;
    for (int e = 0; e < ne; ++e) normal = normal || info[e].mat->kind == spec::MaterialKind::Conductor;
    if (normal)
      warnings.push_back("critical-state analysis: 'conductor' (normal metal) regions carry no eddy currents in "
                         "the time-dependent solve, so the reported dissipation is the HTS loss alone");
  }

  // ---- element roles
  std::map<std::string, double> area;
  for (int e = 0; e < ne; ++e) area[info[e].region] += element_area(sp, e);
  auto winding_J = [&](const spec::Winding& w) {
    if (w.circuit.empty()) return w.ampere_turns / area[w.region];
    for (auto& c : d_.circuits)
      if (c.name == w.circuit) return w.turns * c.current / area[w.region];
    return 0.0;
  };
  bool iron = false;
  std::vector<HTSRole> roles(ne);
  for (int e = 0; e < ne; ++e) {
    HTSRole& ro = roles[e];
    if (body_of_elem[e] >= 0) { ro.master = true; ro.master_id = body_of_elem[e]; ro.nu = 1.0 / mu0; continue; }
    const ElemInfo& x = info[e];
    auto it = mat_of_region.find(x.region);
    if (it != mat_of_region.end()) {
      ro.hts = it->second;
      ro.nu = 1.0 / mu0;  // a superconductor is not magnetic
    } else if (x.mat->kind == spec::MaterialKind::Iron) {
      ro.nu = 1.0 / (mu0 * x.mat->mu_r);
      iron = true;
    } else if (x.mat->kind == spec::MaterialKind::Linear) {
      ro.nu = 1.0 / (mu0 * x.mat->mu_r);
    } else {
      ro.nu = 1.0 / mu0;
    }
    if (x.winding && x.winding->type == spec::WindingType::Azimuthal) ro.J = winding_J(*x.winding);
  }
  if (iron)
    warnings.push_back("critical-state analysis: iron is linearized at its initial permeability mu_r "
                       "(the nonlinear B-H law is not used in the time-dependent solve)");
  {
    // Vacuum cavities fully enclosed by an ideal superconductor are tied to it, as in the static
    // problem.  The critical-state regions are marked "active" so that they are never tied.
    std::vector<ARole> tmp(ne);
    for (int e = 0; e < ne; ++e) {
      tmp[e].master = roles[e].master;
      tmp[e].master_id = roles[e].master_id;
      tmp[e].nu = roles[e].nu;
      tmp[e].J = roles[e].hts >= 0 ? 1.0 : roles[e].J;
    }
    tie_enclosed_cavities(sp, tmp, body_of_curve);
    for (int e = 0; e < ne; ++e) {
      roles[e].master = tmp[e].master;
      roles[e].master_id = tmp[e].master_id;
    }
  }

  // ---- the solver, and a second copy with the regions transparent (the applied field)
  auto make_solver = [&](bool with_hts) {
    std::vector<HTSRole> rr = roles;
    if (!with_hts)
      for (auto& x : rr) x.hts = -1;
    auto cs = std::make_unique<CriticalState>(sp, rr, mats, masters);
    cs->set_open_boundary(kOuterAttr, mb_.domain_radius, 80);
    if (bg_.active()) {
      std::vector<double> psib(sp.ndof());
      for (int i = 0; i < sp.ndof(); ++i) psib[i] = bg_.psi(sp.r[i], sp.z[i]);
      const BackgroundField* bg = &bg_;
      cs->set_background(std::move(psib),
                         [bg](double r, double z) { return r > 0 ? bg->psi(r, z) / r : 0.0; },
                         [bg](double r, double z, double& br, double& bz) { bg->B(r, z, br, bz); });
    }
    cs->set_newton(hs.newton_tol, hs.max_newton);
    cs->setup();
    return cs;
  };
  hts_cs_ = make_solver(true);
  std::unique_ptr<CriticalState> applied = make_solver(false);

  // ---- the drive waveform, refined into time steps
  std::vector<double> ts{hs.times.front()}, scs{hs.scales.front()};
  std::vector<int> breakpoint{0};
  for (size_t k = 1; k < hs.times.size(); ++k) {
    for (int i = 1; i <= hs.steps_per_segment; ++i) {
      const double f = double(i) / hs.steps_per_segment;
      ts.push_back(hs.times[k - 1] + f * (hs.times[k] - hs.times[k - 1]));
      scs.push_back(hs.scales[k - 1] + f * (hs.scales[k] - hs.scales[k - 1]));
    }
    breakpoint.push_back(static_cast<int>(ts.size()) - 1);
  }
  const bool field_cooled =
      std::any_of(hs.regions.begin(), hs.regions.end(), [](auto& g) { return g.initial == "field_cooled"; });
  if (field_cooled && std::any_of(hs.regions.begin(), hs.regions.end(),
                                  [](auto& g) { return g.initial != "field_cooled"; }))
    warnings.push_back("critical-state analysis: mixed cooldown states are treated as field cooled "
                       "(the initial state is one field solution for the whole design)");

  // ---- quadrature helpers for the per-step integrals
  const RefTable& tab = sp.table(sp.quad_rule());
  auto region_integrals = [&](const CriticalState::State& st) {
    struct Agg { double I = 0, Jmax = 0, frac_max = 0, moment = 0; };
    std::vector<Agg> agg(mats.size());
    PointEval pe;
    for (int e = 0; e < ne; ++e) {
      const int h = roles[e].hts;
      if (h < 0 || roles[e].master) continue;
      for (int q = 0; q < tab.nq; ++q) {
        sp.eval(e, tab, q, pe);
        double jc = 0;
        const double J = hts_cs_->J_at(st, e, pe, &jc);
        agg[h].I += J * pe.w;
        agg[h].moment += pi * pe.r * pe.r * J * pe.w;
        agg[h].Jmax = std::max(agg[h].Jmax, std::fabs(J));
        if (jc > 0) agg[h].frac_max = std::max(agg[h].frac_max, std::fabs(J) / jc);
      }
    }
    return agg;
  };
  // Psi with the critical-state field (only the poloidal lab field enters; see post())
  auto psi_of = [&](const CriticalState::State& st) {
    if (!h_pick_) return 0.0;
    double P = 0;
    PointEval pe;
    for (int e = 0; e < ne; ++e) {
      for (int q = 0; q < tab.nq; ++q) {
        sp.eval(e, tab, q, pe);
        double Br, Bz, A = 0, H, mu;
        hts_cs_->field(st, e, pe, Br, Bz, &A);
        h_pick_->field(h_pick_sol_, e, pe, H, mu);
        P += pe.w * pe.r * A * mu * H;
      }
    }
    return P * 2 * pi / I_pick_;
  };
  // field-of-view point location
  const int nfov = static_cast<int>(hs.field_of_view.size());
  mfem::Array<int> fov_e;
  mfem::Array<mfem::IntegrationPoint> fov_ip;
  if (nfov > 0) {
    mfem::DenseMatrix pts(2, nfov);
    for (int i = 0; i < nfov; ++i) { pts(0, i) = hs.field_of_view[i].r; pts(1, i) = hs.field_of_view[i].z; }
    const_cast<mfem::Mesh&>(m).FindPoints(pts, fov_e, fov_ip, false);
    for (int i = 0; i < nfov; ++i)
      if (fov_e[i] < 0)
        warnings.push_back(strcat("critical-state field-of-view point (", hs.field_of_view[i].r, ", ",
                                  hs.field_of_view[i].z, ") is outside the mesh"));
  }
  auto fov_fields = [&](const CriticalState::State& st, const CriticalState& cs, std::vector<double>& Br,
                        std::vector<double>& Bz) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Br.assign(nfov, nan);
    Bz.assign(nfov, nan);
    PointEval pe;
    for (int i = 0; i < nfov; ++i) {
      if (fov_e[i] < 0) continue;
      sp.eval_at(fov_e[i], fov_ip[i], pe);
      cs.field(st, fov_e[i], pe, Br[i], Bz[i]);
    }
  };

  // ---- time stepping
  CriticalState::State st = hts_cs_->start(ts.front(), scs.front(), field_cooled);
  json steps = json::array();
  std::vector<double> cum_loss_at_break(1, 0.0);
  int not_converged = 0;
  double max_rel_res = 0, worst_balance = 0, worst_update = 0, worst_be = 0;
  auto record = [&](int k, const CriticalState::StepInfo* si) {
    const auto agg = region_integrals(st);
    std::vector<double> tBr, tBz, aBr, aBz;
    fov_fields(st, *hts_cs_, tBr, tBz);
    CriticalState::State ast = applied->start(st.t, st.scale, true);
    fov_fields(ast, *applied, aBr, aBz);
    json jr = json::array();
    for (size_t i = 0; i < mats.size(); ++i)
      jr.push_back({{"region", hs.regions[i].region}, {"screening_current_A", agg[i].I},
                    {"max_J_A_m2", agg[i].Jmax}, {"max_J_over_Jc", agg[i].frac_max},
                    {"moment_Am2", agg[i].moment}});
    json jf = json::array();
    for (int i = 0; i < nfov; ++i)
      jf.push_back({{"r_m", hs.field_of_view[i].r}, {"z_m", hs.field_of_view[i].z},
                    {"Br_T", tBr[i]}, {"Bz_T", tBz[i]},
                    {"Br_applied_T", aBr[i]}, {"Bz_applied_T", aBz[i]},
                    {"scif_Br_T", tBr[i] - aBr[i]}, {"scif_Bz_T", tBz[i] - aBz[i]}});
    json j = {{"step", k}, {"t_s", st.t}, {"scale", st.scale}, {"W_reduced_J", st.W_J},
              {"cumulative_loss_J", st.loss_J}, {"cumulative_work_J", st.work_J}, {"regions", jr}};
    if (nfov > 0) j["field_of_view"] = jf;
    if (h_pick_) j["Psi_SI_H_T_m2"] = psi_of(st);
    if (si) {
      j["newton_iterations"] = si->newton;
      j["relative_residual"] = si->rel_residual;
      j["newton_update"] = si->update;
      j["converged"] = si->converged;
      j["converged_on"] = si->converged_on;
      j["loss_J"] = si->loss_J;
      j["work_J"] = si->work_J;
      j["dW_J"] = si->dW_J;
      j["numerical_dissipation_J"] = si->numerical_dissipation_J;
      j["energy_balance_rel"] = si->balance_rel;
      j["energy_balance_backward_euler_rel"] = si->be_balance_rel;
    }
    steps.push_back(j);
  };
  double psi_peak = 0, psi_peak_scale = 0, psi_peak_t = 0;
  auto track_psi = [&]() {
    if (!h_pick_ || std::fabs(st.scale) <= std::fabs(psi_peak_scale)) return;
    psi_peak_scale = st.scale;
    psi_peak_t = st.t;
    psi_peak = steps.back().value("Psi_SI_H_T_m2", 0.0);
  };
  record(0, nullptr);
  track_psi();
  for (size_t k = 1; k < ts.size(); ++k) {
    const CriticalState::StepInfo si = hts_cs_->advance(st, ts[k], scs[k], o.verbose);
    if (!si.converged) ++not_converged;
    max_rel_res = std::max(max_rel_res, si.rel_residual);
    worst_update = std::max(worst_update, si.update);
    worst_be = std::max(worst_be, std::fabs(si.be_balance_rel));
    worst_balance = std::max(worst_balance, std::fabs(si.balance_rel));
    record(static_cast<int>(k), &si);
    track_psi();
    if (std::find(breakpoint.begin(), breakpoint.end(), static_cast<int>(k)) != breakpoint.end())
      cum_loss_at_break.push_back(st.loss_J);
    if (o.verbose > 0 && (k % 10 == 0 || k + 1 == ts.size()))
      log(1, strcat("  critical state: step ", k, "/", ts.size() - 1, " t = ", st.t, " s, scale ", st.scale,
                    ", loss ", st.loss_J, " J"));
  }
  if (not_converged)
    warnings.push_back(strcat("critical-state analysis: ", not_converged, " of ", ts.size() - 1,
                              " time steps did not reach the Newton tolerance (worst update ", worst_update,
                              ", worst relative residual ", max_rel_res, ", worst backward-Euler energy identity ",
                              worst_be, "); raise hts.max_newton or hts.newton_tol"));

  hts_state_ = std::make_unique<CriticalState::State>(st);  // the final state (hts_sample, profiles)
  json out = {{"regions", rj},
              {"drive", {{"times_s", hs.times}, {"scales", hs.scales}, {"steps", ts.size() - 1},
                         {"steps_per_segment", hs.steps_per_segment}}},
              {"initial_state", field_cooled ? "field_cooled" : "zero_field_cooled"},
              {"steps", steps},
              {"total_loss_J", st.loss_J},
              {"total_work_J", st.work_J},
              {"newton",
               {{"max_relative_residual", max_rel_res}, {"max_update", worst_update},
                {"steps_not_converged", not_converged}, {"tolerance", hs.newton_tol},
                {"max_iterations", hs.max_newton},
                {"note", "convergence is measured on the Newton update; the residual ratio is reported for "
                         "reference and is pessimistic (the power-law Jacobian spans many orders of magnitude)"}}},
              {"energy_balance_worst_rel", worst_balance},
              {"energy_balance_backward_euler_worst_rel", worst_be}};

  // AC loss per cycle: the loss between successive returns of the drive to its starting scale
  {
    json cyc = json::array();
    double prev = 0;
    for (size_t k = 1; k < hs.scales.size(); ++k) {
      if (hs.scales[k] != hs.scales.front()) continue;
      if (k + 1 < hs.scales.size() && hs.scales[k + 1] == hs.scales.front()) continue;  // hold at the start
      const double l = cum_loss_at_break[k];
      cyc.push_back(l - prev);
      prev = l;
    }
    if (!cyc.empty()) {
      out["loss_per_cycle_J"] = cyc;
      out["ac_loss_per_cycle_J"] = cyc.back();
    }
  }
  // final state: trapped flux, field quality, screening-current profiles
  {
    const auto agg = region_integrals(st);
    std::vector<double> tBr, tBz, aBr, aBz;
    fov_fields(st, *hts_cs_, tBr, tBz);
    CriticalState::State ast = applied->start(st.t, st.scale, true);
    fov_fields(ast, *applied, aBr, aBz);
    json fj = {{"t_s", st.t}, {"scale", st.scale}, {"W_reduced_J", st.W_J},
               {"note", "W_reduced_J is the energy of the field of the screening currents and windings; "
                        "a background magnet's own energy is excluded, as in the static results"}};
    json jr = json::array();
    for (size_t i = 0; i < mats.size(); ++i)
      jr.push_back({{"region", hs.regions[i].region}, {"screening_current_A", agg[i].I},
                    {"max_J_A_m2", agg[i].Jmax}, {"max_J_over_Jc", agg[i].frac_max},
                    {"moment_Am2", agg[i].moment}});
    fj["regions"] = jr;
    if (nfov > 0) {
      auto quality = [&](const std::vector<double>& B) {
        double lo = 1e300, hi = -1e300, sum = 0;
        int n = 0;
        for (double x : B) {
          if (!std::isfinite(x)) continue;
          lo = std::min(lo, x); hi = std::max(hi, x); sum += x; ++n;
        }
        const double mean = n > 0 ? sum / n : 0.0;
        json j = {{"mean_Bz_T", mean}, {"min_Bz_T", lo}, {"max_Bz_T", hi}};
        j["peak_to_peak_over_mean"] = std::fabs(mean) > 0 ? (hi - lo) / std::fabs(mean) : 0.0;
        return j;
      };
      double scif_max = 0;
      for (int i = 0; i < nfov; ++i)
        if (std::isfinite(tBz[i])) scif_max = std::max(scif_max, std::fabs(tBz[i] - aBz[i]));
      fj["field_quality"] = {{"with_screening_currents", quality(tBz)}, {"applied", quality(aBz)},
                             {"max_scif_Bz_T", scif_max}};
    }
    if (st.scale == 0.0) {
      json tr = {{"moment_Am2", 0.0}};
      double mom = 0;
      for (auto& a : agg) mom += a.moment;
      tr["moment_Am2"] = mom;
      if (nfov > 0) {
        double mx = 0;
        json pts = json::array();
        for (int i = 0; i < nfov; ++i) {
          pts.push_back({{"r_m", hs.field_of_view[i].r}, {"z_m", hs.field_of_view[i].z},
                         {"Br_T", tBr[i]}, {"Bz_T", tBz[i]}});
          if (std::isfinite(tBz[i])) mx = std::max(mx, std::fabs(tBz[i]));
        }
        tr["max_Bz_T"] = mx;
        tr["points"] = pts;
      }
      tr["note"] = "the drive is back at zero: the remaining field and moment are trapped flux";
      fj["trapped"] = tr;
    }
    // radial profile of the screening current density at each region's mid-height
    if (hs.profile_points > 1) {
      json profs = json::array();
      for (size_t i = 0; i < hs.regions.size(); ++i) {
        const double r0 = rj[i]["r_range_m"][0], r1 = rj[i]["r_range_m"][1];
        const double z0 = rj[i]["z_range_m"][0], z1 = rj[i]["z_range_m"][1];
        const double zc = 0.5 * (z0 + z1);
        const int np = hs.profile_points;
        std::vector<double> pr(np), pz(np, zc);
        for (int k = 0; k < np; ++k) pr[k] = r0 + (r1 - r0) * k / (np - 1);
        auto smp = hts_sample(pr, pz);
        json rows = json::array();
        for (int k = 0; k < np; ++k)
          rows.push_back({{"r_m", pr[k]}, {"z_m", zc}, {"J_A_m2", smp[k].J}, {"Jc_A_m2", smp[k].Jc},
                          {"E_V_m", smp[k].E}, {"Bz_T", smp[k].Bz}, {"Br_T", smp[k].Br}});
        profs.push_back({{"region", hs.regions[i].region}, {"z_m", zc}, {"points", rows}});
      }
      fj["current_profiles"] = profs;
    }
    out["final"] = fj;
  }
  // Psi with the critical-state field compared with the ideal-superconductor model
  if (h_pick_) {
    // The baseline Psi is the static solve at full drive, so the comparison is made at the step where
    // the drive is largest; at the final state the drive may be back at zero.
    const double psi_cs = psi_peak, psi_final = psi_of(st);
    const double psi0 = R["coupling"].value("Psi_SI_H_T_m2", 0.0);
    json pj = {{"Psi_ideal_SI_H_T_m2", psi0},
               {"Psi_critical_state_SI_H_T_m2", psi_cs},
               {"at_peak_drive", {{"scale", psi_peak_scale}, {"t_s", psi_peak_t}}},
               {"final", {{"scale", st.scale}, {"t_s", st.t}, {"Psi_SI_H_T_m2", psi_final}}}};
    if (psi0 != 0 && psi_peak_scale != 0) pj["relative_change"] = psi_cs / (psi0 * psi_peak_scale) - 1.0;
    pj["note"] = "Psi recomputed with the critical-state static field and the same pickup mode, at the step "
                 "with the largest drive scale; the baseline is the ideal (Meissner) model at drive scale 1, "
                 "so relative_change divides by the peak scale. Psi(t) of every step is in `steps`";
    out["psi"] = pj;
  } else {
    out["psi"] = {{"note", "Psi is not affected by a poloidal static field for this pickup (or there is no "
                           "pickup): only a port (poloidal) pickup couples to it"}};
  }
  out["seconds"] = timer.seconds();
  R["hts"] = out;
}

std::vector<AxiModel::HTSSample> AxiModel::hts_sample(const std::vector<double>& r,
                                                      const std::vector<double>& z) const {
  AXMP_REQUIRE(hts_cs_ && hts_state_, "this design has no critical-state (hts) analysis");
  AXMP_REQUIRE(r.size() == z.size(), "r and z must have the same length");
  const int n = static_cast<int>(r.size());
  mfem::DenseMatrix pts(2, n);
  for (int i = 0; i < n; ++i) { pts(0, i) = r[i]; pts(1, i) = z[i]; }
  mfem::Array<int> eid;
  mfem::Array<mfem::IntegrationPoint> ips;
  sp_->mesh.FindPoints(pts, eid, ips, false);
  std::vector<HTSSample> out(n);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  PointEval pe;
  for (int i = 0; i < n; ++i) {
    if (eid[i] < 0) {
      out[i].J = out[i].Jc = out[i].E = out[i].Br = out[i].Bz = out[i].A = nan;
      continue;
    }
    sp_->eval_at(eid[i], ips[i], pe);
    out[i].region = sp_->mesh.GetAttribute(eid[i]);
    out[i].hts = hts_cs_->roles()[eid[i]].hts >= 0;
    hts_cs_->field(*hts_state_, eid[i], pe, out[i].Br, out[i].Bz, &out[i].A);
    out[i].E = hts_cs_->E_at(*hts_state_, eid[i], pe);
    out[i].J = hts_cs_->J_at(*hts_state_, eid[i], pe, &out[i].Jc);
  }
  return out;
}

bool AxiModel::fw_fields(int e, const PointEval& pe, cplx B[3], cplx E[3]) const {
  for (int k = 0; k < 3; ++k) B[k] = E[k] = 0.0;
  if (!fw_sol_) return false;
  const Space& sp = *sp_;
  const AxiWave& wv = fw_sol_family_ == "TE" ? *fw_te_ : *fw_tm_;
  const WaveRole& ro = wv.roles()[e];
  const double w = fw_sol_->omega, r = pe.r;
  cplx a = 0, dr = 0, dz = 0;
  if (!ro.excluded && !ro.master) {
    const auto& dd = sp.edofs(e);
    for (size_t i = 0; i < dd.size(); ++i) {
      a += fw_sol_->u[dd[i]] * pe.N[i];
      dr += fw_sol_->u[dd[i]] * pe.dN[2 * i];
      dz += fw_sol_->u[dd[i]] * pe.dN[2 * i + 1];
    }
  }
  const cplx curl_r = -dz, curl_z = dr + (r > 0 ? a / r : dr);  // curl of (u phi-hat)
  const cplx I1(0.0, 1.0);
  if (fw_sol_family_ == "TE") {  // u = A_phi: B = curl A, E = i omega A (conductor interiors: 0)
    if (ro.master || ro.excluded) return true;
    B[0] = curl_r;
    B[2] = curl_z;
    E[1] = I1 * w * a;
  } else {  // u = H' = H_phi - H_MQS: B_phi = mu H_phi, E = (i / omega eps) curl H'
    if (ro.excluded) return true;
    double H = 0, mu = mu0;
    h_pick_->field(h_pick_sol_, e, pe, H, mu);
    // an object law: its full-wave permeability at the scene frequency
    const cplx mu_c = ro.mass_at ? ro.mass_at(w, e, pe) : cplx(mu);
    B[1] = mu_c * (H / I_pick_ + a);
    const cplx f = I1 / (w * fw_eps_[e]);
    E[0] = f * curl_r;
    E[2] = f * curl_z;
  }
  return true;
}

json run_design(const json& doc, const SolveOptions& o) {
  AxiModel model(spec::parse_design(doc));
  model.run(o);
  return model.results();
}

}  // namespace axmp
