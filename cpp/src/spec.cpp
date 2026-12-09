#include "axionmultiphysics/spec.hpp"
#include "axionmultiphysics/model_schema.hpp"
#include "axionmultiphysics/pml.hpp"
#include "axionmultiphysics/spec_model.hpp"
#include "error_json.hpp"
#include "model_errors.hpp"
#include "axionmultiphysics/materials.hpp"
#include "axionmultiphysics/units.hpp"
#include "spec_internal.hpp"
#include "bh_laws.hpp"
#include "background_terms.hpp"

#include <algorithm>
#include <cctype>
#include <limits>
#include <cmath>
#include <fstream>
#include <functional>
#include <set>

#include "axionmultiphysics/core.hpp"
#include "axionmultiphysics/prescribed_source.hpp"
#include "axionmultiphysics/surface_resistance.hpp"
#include "axionmultiphysics/units.hpp"

namespace axmp::spec {
namespace detail {

thread_local bool g_planar = false;

void check_nonneg_r(double r, const std::string& path) {
  if (g_planar) return;  // cross-section designs: (x, y) anywhere in the plane
  if (r < -1e-12) {
    throw Error(strcat("radius r = ", r, " is negative"), path,
                "Axisymmetric geometry lives in the half-plane r >= 0; r is the distance from the symmetry axis.");
  }
}

// Per-vertex polygon fillets: check that the tangent points of neighbouring corners fit on the
// shared edge.  Mirrors polygon_wire() in cpp/apps/axmp_mesher.cpp, so that a bad radius is a
// spec error with a path instead of an OpenCASCADE failure.
void check_polygon_fillets(const std::vector<Vec2>& P, const std::vector<double>& f, const std::string& path) {
  const size_t n = P.size();
  if (f.size() != n) return;
  std::vector<double> d(n, 0.0), len(n, 0.0);
  for (size_t i = 0; i < n; ++i) {
    const Vec2& p = P[(i + n - 1) % n];
    const Vec2& v = P[i];
    const Vec2& q = P[(i + 1) % n];
    const double ux = p.r - v.r, uy = p.z - v.z, wx = q.r - v.r, wy = q.z - v.z;
    const double lu = std::hypot(ux, uy), lw = std::hypot(wx, wy);
    if (!(lu > 0) || !(lw > 0)) {
      throw Error(strcat("polygon vertex ", i, " coincides with its neighbour"), path,
                  "Remove the duplicate point.");
    }
    len[i] = lw;  // length of edge i -> i+1
    if (f[i] <= 0) continue;
    const double ang = std::acos(std::clamp((ux * wx + uy * wy) / (lu * lw), -1.0, 1.0));
    if (ang < 1e-6 || std::fabs(M_PI - ang) < 1e-6) continue;  // no corner to round
    d[i] = f[i] / std::tan(ang / 2);
  }
  for (size_t i = 0; i < n; ++i) {
    const size_t j = (i + 1) % n;
    if (d[i] + d[j] > len[i] * (1 + 1e-9)) {
      throw Error(strcat("polygon fillets at vertices ", i, " and ", j, " need ", d[i], " + ", d[j], " = ",
                         d[i] + d[j], " m of the edge between them, which is only ", len[i], " m long"),
                  path, "Reduce the fillet radii or move the vertices apart.");
    }
  }
}

Shape parse_shape(const Node& n) {
  if (!n.j.is_object() || n.j.size() != 1) {
    throw Error("a shape must be an object with exactly one key", n.path,
                "Use one of rect, frame, polygon, contour, disk, union, difference.");
  }
  const std::string k = n.j.begin().key();
  Node b = n.at(k);
  Shape s;
  if (k == "rect" || k == "frame") {
    if (g_planar) b.only({"r", "z", "x", "y", "fillet", "thickness"});
    else b.only({"r", "z", "fillet", "thickness"});
    s.kind = (k == "rect") ? Shape::Kind::Rect : Shape::Kind::Frame;
    const char* kr = "r";
    const char* kz = "z";
    if (g_planar) {  // cross-section: "x"/"y" are the names of the two coordinates ("r"/"z" accepted too)
      if (b.has("x") == b.has("r") || b.has("y") == b.has("z"))
        throw Error("a cross-section rect needs exactly one of 'x' or 'r' and one of 'y' or 'z'", b.path,
                    "Use {\"rect\": {\"x\": [x0, x1], \"y\": [y0, y1]}}.");
      if (b.has("x")) kr = "x";
      if (b.has("y")) kz = "y";
    }
    auto [r0, r1] = b.at(kr).range();
    auto [z0, z1] = b.at(kz).range();
    s.r0 = r0; s.r1 = r1; s.z0 = z0; s.z1 = z1;
    check_nonneg_r(r0, b.path + "/r");
    s.fillet = b.num("fillet", 0.0);
    if (s.fillet < 0) throw Error("fillet must be >= 0", b.path + "/fillet");
    double minside = std::min(r1 - r0, z1 - z0);
    if (s.fillet > 0.5 * minside * (1 + 1e-12)) {
      throw Error(strcat("fillet ", s.fillet, " exceeds half the smallest side ", 0.5 * minside), b.path + "/fillet");
    }
    if (s.kind == Shape::Kind::Frame) {
      s.thickness = b.req_num("thickness");
      if (!(s.thickness > 0) || 2 * s.thickness >= minside) {
        throw Error(strcat("frame thickness must be > 0 and < half the smallest side (", 0.5 * minside, ")"),
                    b.path + "/thickness");
      }
    } else if (b.has("thickness")) {
      throw Error("'thickness' only applies to frame shapes", b.path + "/thickness");
    }
  } else if (k == "polygon") {
    s.kind = Shape::Kind::Polygon;
    Node pts = b.has("points") ? b.at("points") : b;
    if (b.j.is_object()) b.only({"points", "fillet", "fillets"});
    if (!pts.j.is_array() || pts.j.size() < 3) throw Error("a polygon needs at least 3 points", pts.path);
    if (b.j.is_object()) s.fillet = b.num("fillet", 0.0);
    if (s.fillet < 0) throw Error("fillet must be >= 0", b.path + "/fillet");
    // Points are [r, z] or [r, z, fillet_radius]; a per-vertex radius overrides the shape's `fillet`.
    std::vector<double> per(pts.j.size(), s.fillet);
    bool any_per = false;
    for (size_t i = 0; i < pts.j.size(); ++i) {
      Node p = pts.at(i);
      if (!p.j.is_array() || p.j.size() < 2 || p.j.size() > 3)
        throw Error("expected a point [r, z] or [r, z, fillet]", p.path);
      s.points.push_back(Vec2{p.at(size_t(0)).num(), p.at(size_t(1)).num()});
      check_nonneg_r(s.points.back().r, p.path);
      if (p.j.size() == 3) {
        per[i] = p.at(size_t(2)).num();
        any_per = true;
        if (per[i] < 0) throw Error("a per-vertex fillet radius must be >= 0", strcat(p.path, "/2"));
      }
    }
    if (b.j.is_object() && b.has("fillets")) {
      if (any_per)
        throw Error("give per-vertex fillet radii either as a third point coordinate or as 'fillets', not both",
                    b.path + "/fillets");
      Node fl = b.at("fillets");
      if (!fl.j.is_array() || fl.j.size() != s.points.size())
        throw Error(strcat("'fillets' must be a list of ", s.points.size(), " radii, one per polygon point"),
                    fl.path, "Omit it, or use a third coordinate [r, z, fillet] on the points instead.");
      for (size_t i = 0; i < fl.j.size(); ++i) {
        per[i] = fl.at(i).num();
        if (per[i] < 0) throw Error("a fillet radius must be >= 0", fl.at(i).path);
      }
      any_per = true;
    }
    if (any_per) {
      check_polygon_fillets(s.points, per, b.path);
      s.fillets = per;
    } else if (s.fillet > 0) {
      check_polygon_fillets(s.points, per, b.path + "/fillet");
    }
  } else if (k == "disk") {
    if (g_planar) b.only({"center", "radius", "pivot", "arm", "angle_deg"});
    else b.only({"center", "radius"});
    s.kind = Shape::Kind::Disk;
    if (b.has("arm") || b.has("angle_deg")) {
      // cross-section rod placement: centre = pivot + arm (cos angle, sin angle), angle from +x towards +y
      if (b.has("center"))
        throw Error("give a disk either 'center' or 'arm'/'angle_deg' (with an optional 'pivot'), not both", b.path);
      const double arm = b.req_num("arm"), ang = b.req_num("angle_deg") * M_PI / 180.0;
      if (!(arm >= 0)) throw Error("arm must be >= 0 (the distance from the pivot to the disk centre)", b.path + "/arm");
      const Vec2 pv = b.has("pivot") ? b.at("pivot").vec2() : Vec2{0.0, 0.0};
      s.center = Vec2{pv.r + arm * std::cos(ang), pv.z + arm * std::sin(ang)};
    } else {
      if (b.has("pivot")) throw Error("'pivot' needs 'arm' and 'angle_deg'", b.path + "/pivot");
      s.center = b.at("center").vec2();
    }
    s.radius = b.req_num("radius");
    if (!(s.radius > 0)) throw Error("disk radius must be > 0", b.path + "/radius");
    check_nonneg_r(s.center.r, b.path + "/center");  // parts at r < 0 are clipped (sphere on the axis)
  } else if (k == "union" || k == "difference") {
    s.kind = (k == "union") ? Shape::Kind::Union : Shape::Kind::Difference;
    if (!b.j.is_array() || b.j.size() < 2) throw Error(k + " needs a list of at least two shapes", b.path);
    for (size_t i = 0; i < b.j.size(); ++i) s.children.push_back(parse_shape(b.at(i)));
  } else if (k == "contour") {
    // closed loop of lines and axis-aligned elliptical arcs; the mesher builds the arcs exactly
    // (rational quadratic B-splines), so a curved wall is smooth instead of faceted (docs/design_format.md)
    b.only({"start", "segments"});
    s.kind = Shape::Kind::Contour;
    s.start = b.at("start").vec2();
    check_nonneg_r(s.start.r, b.path + "/start");
    Node sg = b.at("segments");
    if (!sg.j.is_array() || sg.j.empty()) throw Error("a contour needs a non-empty list of segments", sg.path);
    Vec2 cur = s.start;
    for (size_t i = 0; i < sg.j.size(); ++i) {
      Node q = sg.at(i);
      if (!q.j.is_object() || q.j.size() != 1)
        throw Error("a contour segment is {\"line\": [r, z]} or {\"ellipse\": {\"center\": [r, z], \"axes\": [ar, az], "
                    "\"t\": [t0, t1]}}", q.path);
      const std::string sk = q.j.begin().key();
      Node v = q.at(sk);
      Shape::ContourSeg c;
      if (sk == "line") {
        c.to = v.vec2();
        check_nonneg_r(c.to.r, v.path);
      } else if (sk == "ellipse") {
        v.only({"center", "axes", "t"});
        c.ellipse = true;
        c.center = v.at("center").vec2();
        Node ax = v.at("axes");
        if (!ax.j.is_array() || ax.j.size() != 2) throw Error("expected the semi-axes [ar, az]", ax.path);
        c.ar = ax.at(size_t(0)).num();
        c.az = ax.at(size_t(1)).num();
        if (!(c.ar > 0) || !(c.az > 0)) throw Error("ellipse semi-axes must be > 0", ax.path);
        Node tt = v.at("t");
        if (!tt.j.is_array() || tt.j.size() != 2) throw Error("expected the parameter range [t0, t1] (radians)", tt.path);
        c.t0 = tt.at(size_t(0)).num();
        c.t1 = tt.at(size_t(1)).num();
        if (!(std::fabs(c.t1 - c.t0) > 1e-12) || std::fabs(c.t1 - c.t0) >= 2 * M_PI)
          throw Error(strcat("ellipse arc parameter range [", c.t0, ", ", c.t1, "] must span more than 0 and less than "
                             "2 pi"), tt.path, "point(t) = center + (ar cos t, az sin t), t in radians.");
        const Vec2 p0{c.center.r + c.ar * std::cos(c.t0), c.center.z + c.az * std::sin(c.t0)};
        const double scale = std::max({c.ar, c.az, std::fabs(c.center.r), std::fabs(c.center.z)});
        if (std::hypot(p0.r - cur.r, p0.z - cur.z) > 1e-9 * scale)
          throw Error(strcat("ellipse arc starts at (", p0.r, ", ", p0.z, ") but the contour is at (", cur.r, ", ", cur.z,
                             ")"), v.path + "/t", "Each segment must start where the previous one ends.");
        c.to = Vec2{c.center.r + c.ar * std::cos(c.t1), c.center.z + c.az * std::sin(c.t1)};
        if (std::fabs(c.t1 - c.t0) * std::max(c.ar, c.az) <= 1e-7)
          throw Error("ellipse arc is shorter than 1e-7 m (the CAD kernel's tolerance)", v.path + "/t");
        {  // r >= 0 along the arc: its smallest r is at an end point or at t = pi (mod 2 pi) inside [t0, t1]
          const double lo = std::min(c.t0, c.t1), hi = std::max(c.t0, c.t1);
          const double kpi = std::ceil((lo - M_PI) / (2 * M_PI));
          const bool has_pi = M_PI + 2 * M_PI * kpi <= hi;
          const double rmin = has_pi ? c.center.r - c.ar
                                     : std::min(c.center.r + c.ar * std::cos(c.t0), c.center.r + c.ar * std::cos(c.t1));
          check_nonneg_r(rmin + 1e-12 * scale, v.path);
        }
      } else {
        throw Error("unknown contour segment '" + sk + "'", q.path, "Use line or ellipse.");
      }
      // OpenCASCADE merges points closer than 1e-7 m (its confusion tolerance): shorter segments cannot be built
      if (!c.ellipse && std::hypot(c.to.r - cur.r, c.to.z - cur.z) <= 1e-7)
        throw Error(strcat("contour segment ", i, " is shorter than 1e-7 m (the CAD kernel's tolerance)"), q.path,
                    "Remove the segment or merge it with its neighbour.");
      cur = c.to;
      s.segments.push_back(c);
    }
    if (s.segments.size() < 2) throw Error("a contour needs at least two segments", sg.path);
    {  // the closing segment back to start: either absent (end == start) or a proper line
      const double gap = std::hypot(cur.r - s.start.r, cur.z - s.start.z);
      if (gap > 0 && gap <= 1e-7 && gap > 1e-12)
        throw Error("the contour ends within 1e-7 m of its start but not on it (the closing line would be degenerate)",
                    sg.path, "End the last segment exactly at 'start', or leave a gap > 1e-7 m for a closing line.");
    }
  } else if (k == "imported") {
    // COMSOL 2D import: the region's elements are read from mesh.file (attribute 2 + region index)
    if (!b.j.is_object()) throw Error("imported must be an object (provenance, e.g. {\"comsol_domains\": [3]})", b.path);
    s.kind = Shape::Kind::Imported;
    s.imported = b.j;
  } else {
    throw Error("unknown shape type '" + k + "'", n.path, "Use one of rect, frame, polygon, contour, disk, union, difference.");
  }
  return s;
}

Path parse_path(const Node& n) {
  if (!n.j.is_object() || n.j.size() != 1) {
    throw Error("a path must be an object with exactly one key", n.path, "Use one of segment, polyline, rect, arc.");
  }
  const std::string k = n.j.begin().key();
  Node b = n.at(k);
  Path p;
  if (k == "segment") {
    p.kind = Path::Kind::Segment;
    if (!b.j.is_array() || b.j.size() != 2) throw Error("a segment is [[r0, z0], [r1, z1]]", b.path);
    p.points = {b.at(size_t(0)).vec2(), b.at(size_t(1)).vec2()};
  } else if (k == "polyline") {
    b.only({"points", "closed"});
    p.kind = Path::Kind::Polyline;
    Node pts = b.at("points");
    if (!pts.j.is_array() || pts.j.size() < 2) throw Error("a polyline needs at least 2 points", pts.path);
    for (size_t i = 0; i < pts.j.size(); ++i) p.points.push_back(pts.at(i).vec2());
    p.closed = b.boolean("closed", false);
  } else if (k == "rect") {
    if (g_planar) b.only({"r", "z", "x", "y", "fillet"});
    else b.only({"r", "z", "fillet"});
    p.kind = Path::Kind::Rect;
    const char* kr = (g_planar && b.has("x")) ? "x" : "r";
    const char* kz = (g_planar && b.has("y")) ? "y" : "z";
    auto [r0, r1] = b.at(kr).range();
    auto [z0, z1] = b.at(kz).range();
    p.r0 = r0; p.r1 = r1; p.z0 = z0; p.z1 = z1;
    p.fillet = b.num("fillet", 0.0);
  } else if (k == "arc") {
    b.only({"center", "radius", "angles"});
    p.kind = Path::Kind::Arc;
    p.center = b.at("center").vec2();
    p.radius = b.req_num("radius");
    auto [a0, a1] = b.at("angles").range();
    p.angle0 = a0; p.angle1 = a1;
    const Node an = b.at("angles");
    if (!(p.radius > 0)) throw model::msg::arc_radius(p.radius, b.path + "/radius");
    // a full turn is allowed, with the slack of the rounding of 2 * pi written as a sum or a product
    if (!std::isfinite(a0) || !std::isfinite(a1) || std::fabs(a1 - a0) > 2 * M_PI * (1 + 1e-12)) {
      throw model::msg::arc_span(a0, a1, an.path);
    }
    if (p.radius * std::fabs(a1 - a0) <= 1e-7) throw model::msg::arc_length(p.radius * std::fabs(a1 - a0), an.path);
    if (!g_planar) {  // designs in (r, z) have an axis; planar and cross-section designs do not. Smallest r of the arc: the
                      // leftmost point if it is swept, else an end point
      const double k = std::ceil((a0 - M_PI) / (2 * M_PI));
      const double min_r = (M_PI + 2 * M_PI * k <= a1)
                               ? p.center.r - p.radius
                               : std::min(p.center.r + p.radius * std::cos(a0), p.center.r + p.radius * std::cos(a1));
      if (min_r < -1e-12) throw model::msg::arc_negative_r(min_r, b.path);
    }
  } else {
    throw Error("unknown path type '" + k + "'", n.path, "Use one of segment, polyline, rect, arc.");
  }
  for (auto& q : p.points) check_nonneg_r(q.r, b.path);
  return p;
}

Vec3 vec3(const Node& n) {
  if (!n.j.is_array() || n.j.size() != 3) throw Error("expected a point/vector [x, y, z]", n.path);
  return Vec3{n.at(size_t(0)).num(), n.at(size_t(1)).num(), n.at(size_t(2)).num()};
}

Solid parse_solid(const Node& n) {
  if (!n.j.is_object()) throw Error("a solid must be an object", n.path);
  Solid s;
  std::string k;
  for (auto it = n.j.begin(); it != n.j.end(); ++it) {
    if (it.key() == "rotate" || it.key() == "translate") continue;
    if (!k.empty()) throw Error("a solid has exactly one primitive key (plus optional rotate/translate)", n.path);
    k = it.key();
  }
  if (k.empty()) throw Error("missing solid primitive", n.path,
                             "Use box, cylinder, sphere, torus, cone, revolve, extrude, wedge_frame, step, union, difference, "
                             "intersection (or imported, with mesh.file).");
  Node b = n.at(k);
  if (k == "box") {
    b.only({"min", "max"});
    s.kind = Solid::Kind::Box;
    s.p0 = vec3(b.at("min"));
    s.p1 = vec3(b.at("max"));
    if (!(s.p1.x > s.p0.x && s.p1.y > s.p0.y && s.p1.z > s.p0.z)) throw Error("box needs max > min in x, y, z", b.path);
  } else if (k == "cylinder" || k == "cone") {
    s.kind = k == "cylinder" ? Solid::Kind::Cylinder : Solid::Kind::Cone;
    if (k == "cylinder") b.only({"base", "axis", "radius"});
    else b.only({"base", "axis", "r1", "r2"});
    s.p0 = vec3(b.at("base"));
    s.p1 = vec3(b.at("axis"));
    if (k == "cylinder") s.r1 = b.req_num("radius");
    else { s.r1 = b.req_num("r1"); s.r2 = b.req_num("r2"); }
    if (!(s.r1 > 0)) throw Error("radius must be positive", b.path);
  } else if (k == "sphere") {
    b.only({"center", "radius"});
    s.kind = Solid::Kind::Sphere;
    s.center = vec3(b.at("center"));
    s.r1 = b.req_num("radius");
  } else if (k == "torus") {
    b.only({"center", "axis", "major", "minor"});
    s.kind = Solid::Kind::Torus;
    s.center = vec3(b.at("center"));
    if (b.has("axis")) s.axis = vec3(b.at("axis"));
    s.r1 = b.req_num("major");
    s.r2 = b.req_num("minor");
    if (!(s.r1 > s.r2 && s.r2 > 0)) throw Error("torus needs major > minor > 0", b.path);
  } else if (k == "revolve") {
    b.only({"profile", "center", "axis", "angles"});
    s.kind = Solid::Kind::Revolve;
    s.profile = parse_shape(b.at("profile"));
    if (b.has("center")) s.center = vec3(b.at("center"));
    if (b.has("axis")) s.axis = vec3(b.at("axis"));
    if (b.has("angles")) {
      auto [a0, a1] = b.at("angles").range();
      s.angle0 = a0;
      s.angle1 = a1;
      if (a1 - a0 > 360 + 1e-9) throw Error("revolve angle range exceeds 360 degrees", b.path + "/angles");
    }
  } else if (k == "extrude") {
    b.only({"polygon", "z"});
    s.kind = Solid::Kind::Extrude;
    Node pts = b.at("polygon");
    if (!pts.j.is_array() || pts.j.size() < 3) throw Error("extrude polygon needs >= 3 points", pts.path);
    for (size_t i = 0; i < pts.j.size(); ++i) s.polygon.push_back(pts.at(i).vec2());
    auto [z0, z1] = b.at("z").range();
    s.z0 = z0;
    s.z1 = z1;
  } else if (k == "step") {
    b.only({"file", "scale"});
    s.kind = Solid::Kind::Step;
    s.file = b.req_str("file");
    s.scale = b.num("scale", 1.0);
  } else if (k == "wedge_frame") {
    // boolean-free polyhedral coil-case frame (see cpp/apps/axmp_mesher.cpp).
    // Every value is evaluated here (expressions of named parameters allowed) and the mesher gets numbers only,
    // like the other solids (axmp-mesher does not evaluate expressions).
    b.only({"polygon", "hole", "tan_a", "c_pos", "c_neg"});
    s.kind = Solid::Kind::WedgeFrame;
    json w = json::object();
    w["tan_a"] = b.req_num("tan_a");
    w["c_pos"] = b.req_num("c_pos");
    w["c_neg"] = b.req_num("c_neg");
    const double ta = w["tan_a"], cp = w["c_pos"], cn = w["c_neg"];
    for (const char* key : {"polygon", "hole"}) {
      if (!b.has(key)) { if (std::string(key) == "polygon") throw Error("wedge_frame needs a polygon", b.path); continue; }
      Node pts = b.at(key);
      if (!pts.j.is_array() || pts.j.size() < 3) throw Error(std::string("wedge_frame ") + key + " needs >= 3 points", pts.path);
      json arr = json::array();
      for (size_t i = 0; i < pts.j.size(); ++i) {
        const Vec2 q = pts.at(i).vec2();
        if (!(2 * ta * q.r - cp - cn > 0))
          throw Error(strcat("wedge_frame width 2*tan_a*x - c_pos - c_neg = ", 2 * ta * q.r - cp - cn, " is not positive at x = ", q.r),
                      strcat(pts.path, "/", i), "Every polygon and hole vertex needs x > (c_pos + c_neg) / (2 tan_a).");
        arr.push_back(json::array({q.r, q.z}));
      }
      w[key] = arr;
    }
    s.wedge = w;
  } else if (k == "imported") {
    // COMSOL import (docs/comsol_import.md): the region's elements are read from mesh.file with the
    // region's attribute; there is no CAD.  The object is free-form provenance (e.g. the COMSOL domain numbers).
    if (!b.j.is_object()) throw Error("imported must be an object (provenance, e.g. {\"comsol_domains\": [6]})", b.path);
    if (n.has("rotate") || n.has("translate"))
      throw Error("an imported region cannot be transformed: its elements come from mesh.file as they are", n.path);
    s.kind = Solid::Kind::Imported;
    s.imported = b.j;
  } else if (k == "union" || k == "difference" || k == "intersection") {
    s.kind = k == "union" ? Solid::Kind::Union : k == "difference" ? Solid::Kind::Difference : Solid::Kind::Intersection;
    if (!b.j.is_array() || b.j.size() < 2) throw Error(k + " needs a list of at least two solids", b.path);
    for (size_t i = 0; i < b.j.size(); ++i) s.children.push_back(parse_solid(b.at(i)));
  } else {
    throw Error("unknown solid '" + k + "'", n.path,
                "Use box, cylinder, sphere, torus, cone, revolve, extrude, wedge_frame, step, union, difference, "
                "intersection.");
  }
  if (n.has("rotate")) {
    Node r = n.at("rotate");
    r.only({"axis", "angle_deg", "origin"});
    s.has_rotation = true;
    s.rot_axis = vec3(r.at("axis"));
    s.rot_deg = r.req_num("angle_deg");
    if (r.has("origin")) s.rot_origin = vec3(r.at("origin"));
  }
  if (n.has("translate")) s.translate = vec3(n.at("translate"));
  return s;
}

Constraint parse_constraint(const Node& n) {
  n.only({"net_current", "flux"});
  if (n.j.size() != 1) throw Error("give exactly one of net_current or flux", n.path);
  Constraint c;
  if (n.has("net_current")) {
    c.kind = Constraint::Kind::NetCurrent;
    c.value = n.at("net_current").num();
  } else {
    c.kind = Constraint::Kind::Flux;
    c.value = n.at("flux").num();
  }
  return c;
}

// ---- mechanics / thermal material blocks ----
void parse_mechanical(const Node& n, MechanicalProps& m) {
  n.only({"E_Pa", "nu", "alpha", "notes"});
  m.given = true;
  m.E_Pa = n.req_num("E_Pa");
  m.nu = n.req_num("nu");
  m.alpha = n.num("alpha", 0.0);
  m.notes = n.str("notes", "");
  if (!(m.E_Pa > 0)) throw Error("E_Pa (Young's modulus) must be positive", n.path + "/E_Pa");
  if (!(m.nu > -1.0 && m.nu < 0.5)) {
    throw Error(strcat("Poisson's ratio nu = ", m.nu, " must satisfy -1 < nu < 0.5"), n.path + "/nu",
                "nu = 0.5 is incompressible and makes the displacement formulation singular.");
  }
}

void parse_thermal_material(const Node& n, ThermalProps& t) {
  n.only({"k_W_mK", "notes"});
  t.given = true;
  t.notes = n.str("notes", "");
  Node k = n.at("k_W_mK");
  if (k.j.is_array()) {
    if (k.j.size() < 2) throw Error("a k(T) table needs at least two [T, k] pairs", k.path);
    for (size_t i = 0; i < k.j.size(); ++i) {
      Node row = k.at(i);
      if (!row.j.is_array() || row.j.size() != 2) throw Error("each k(T) entry is [T_K, k_W_mK]", row.path);
      t.kT_T.push_back(row.at(size_t(0)).num());
      t.kT_k.push_back(row.at(size_t(1)).num());
    }
    for (size_t i = 0; i < t.kT_T.size(); ++i) {
      if (!(t.kT_k[i] > 0)) throw Error("k must be positive", k.path);
      if (i > 0 && !(t.kT_T[i] > t.kT_T[i - 1]))
        throw Error("the k(T) table must be strictly increasing in T", k.path);
    }
    t.k_const = t.kT_k.front();
  } else {
    t.k_const = k.num();
    if (!(t.k_const > 0)) throw Error("k_W_mK must be positive", k.path);
  }
}
// ---- end mechanics / thermal material blocks ----

// ---- the object form of a material's B-H law ("bh": {"law": "table", ...}) ----
namespace {

// Pool-adjacent-violators (equal weights, least squares): the nearest non-decreasing sequence.
std::vector<double> isotonic_fit(const std::vector<double>& y) {
  std::vector<std::pair<double, double>> blocks;  // sum, count
  for (double v : y) {
    blocks.push_back({v, 1.0});
    while (blocks.size() > 1 &&
           blocks[blocks.size() - 2].first / blocks[blocks.size() - 2].second > blocks.back().first / blocks.back().second) {
      const auto top = blocks.back();
      blocks.pop_back();
      blocks.back().first += top.first;
      blocks.back().second += top.second;
    }
  }
  std::vector<double> out;
  for (const auto& b : blocks)
    for (int k = 0; k < static_cast<int>(b.second); ++k) out.push_back(b.first / b.second);
  return out;
}

}  // namespace

// ---- the analytic, expression, temperature and effective kinds of the object form ----
namespace {

namespace Cc = axmp::model::codes;
namespace Ee = axmp::model::msg;

Error lawerr(const std::string& what, const std::string& where, const std::string& hint, const char* code, const json& details = nullptr) {
  return Ee::coded(what, where, hint, code, details);
}

bool is_name(const std::string& s) {
  if (s.empty() || !(std::isalpha(static_cast<unsigned char>(s[0])) || s[0] == '_')) return false;
  for (char ch : s)
    if (!(std::isalnum(static_cast<unsigned char>(ch)) || ch == '_')) return false;
  return true;
}

bool is_family(const std::string& k) {
  return k == "langevin" || k == "brillouin" || k == "tanh" || k == "froehlich_kennelly" || k == "arctan";
}

// at_T_K on a single law (one-member family): it needs the T_K of the data and must equal it; a member of a temperature
// family has none.
void check_at_T_K(const Node& b, bool member) {
  if (!b.has("at_T_K")) return;
  if (member)
    throw lawerr("a member of a temperature family has no at_T_K: the family's own at_T_K selects the temperature", b.path + "/at_T_K",
                 "Remove it from the member.", Cc::law_not_applicable);
  if (!b.has("T_K"))
    throw lawerr("at_T_K needs the T_K of the data", b.path + "/at_T_K", "Give the temperature T_K at which the data were measured.",
                 Cc::law_not_applicable);
  const double at = b.at("at_T_K").num(), tk = b.at("T_K").num();
  if (!(at > 0.0)) throw Error("at_T_K must be > 0", b.path + "/at_T_K");
  if (at != tk)
    throw lawerr("the operating temperature " + Ee::jnum(at) + " K is outside the temperatures of the law's curves (" + Ee::jnum(tk) +
                     " to " + Ee::jnum(tk) + " K): the law is not extrapolated in temperature",
                 b.path + "/at_T_K", "Add a curve at or beyond " + Ee::jnum(at) + " K.", Cc::law_temperature_out_of_range,
                 {{"at_T_K", at}, {"T_K_min", tk}, {"T_K_max", tk}, {"members_T_K", json::array({tk})}});
}

// role: 0 the material's law, 1 a member of a temperature family, 2 the base law of an effective curve
void parse_law_node(const Node& b, spec::BHCurve& c, std::vector<Error>& warns, int role);

void parse_analytic(const Node& b, spec::BHCurve& c, std::vector<Error>& warns, int role, const std::string& kind) {
  const std::string P = b.path;
  auto pinv = [&](const std::string& key, double v, const std::string& valid) {
    return lawerr("the parameter " + key + " = " + Ee::jnum(v) + " of the " + kind + " law is outside its domain (" + valid + ")", P + "/" + key,
                  "Check the value and its unit; the domain of " + key + " is " + valid + ".", Cc::law_parameter_invalid,
                  {{"parameter", key}, {"value", v}, {"valid", valid}});
  };
  const bool family = is_family(kind);
  std::vector<const char*> keys = {"law", "curve", "T_K", "at_T_K", "source"};
  auto add = [&](std::initializer_list<const char*> l) { for (const char* k : l) keys.push_back(k); };
  if (role == 0) add({"small_signal"});  // the material's own law
  if (family) {
    add({"Ms_A_m", "Js_T", "a_A_m", "mu_r_initial"});
    if (kind == "brillouin") add({"J"});
  } else if (kind == "brauer") add({"k1_m_H", "k2_1_T2", "k3_m_H"});
  else if (kind == "marrocco") add({"alpha", "tau", "c", "epsilon"});
  else if (kind == "smooth_knee") add({"mu_r", "B_sat_T", "knee_width_T"});
  else if (kind == "knee") add({"mu_r", "B_sat_T", "allow_c0"});
  else if (kind == "expression") add({"of", "gives", "expr", "range", "parameters", "out_of_range"});
  {
    if (!b.j.is_object()) throw Error("expected an object", b.path);
    std::string list;
    for (auto it = b.j.begin(); it != b.j.end(); ++it)
      if (std::find_if(keys.begin(), keys.end(), [&](const char* k) { return it.key() == k; }) == keys.end()) {
        for (const char* a : keys) list += (list.empty() ? "" : ", ") + std::string(a);
        throw Error("unknown field '" + it.key() + "'", b.path, "Allowed fields here: " + list + ".");
      }
  }
  check_at_T_K(b, role == 1);
  json doc = {{"law", kind}};
  const std::string curve = b.str("curve", "unknown");
  if (curve != "anhysteretic" && curve != "initial" && curve != "normal" && curve != "unknown")
    throw Ee::law_unknown_option("curve", curve, P + "/curve", "Use \"anhysteretic\", \"initial\", \"normal\" or \"unknown\".");
  doc["curve"] = curve;
  doc["source"] = b.str("source", "");
  if (b.has("T_K")) {
    const double T = b.at("T_K").num();
    if (!(T > 0.0)) throw Error("T_K must be > 0", P + "/T_K");
    doc["T_K"] = T;
    c.T_K = T;
  }
  if (b.has("at_T_K")) doc["at_T_K"] = b.at("at_T_K").num();
  auto pos = [&](const char* k) {
    const double v = b.req_num(k);
    if (!(v > 0)) throw pinv(k, v, "> 0");
    doc[k] = v;
    return v;
  };
  if (family) {
    const bool hasMs = b.has("Ms_A_m"), hasJs = b.has("Js_T");
    if (hasMs == hasJs)
      throw lawerr(std::string("give exactly one of Ms_A_m (the saturation magnetization, A/m) and Js_T (the saturation polarization mu0 Ms, T); ") +
                       (hasMs ? "both are given" : "neither is given"),
                   P, "", Cc::law_parameter_invalid, {{"exactly_one_of", json::array({"Ms_A_m", "Js_T"})}});
    pos(hasMs ? "Ms_A_m" : "Js_T");
    const bool hasa = b.has("a_A_m"), hasmu = b.has("mu_r_initial");
    if (hasa == hasmu)
      throw lawerr(std::string("give exactly one of a_A_m (the field scale, A/m) and mu_r_initial (the initial relative permeability); ") +
                       (hasa ? "both are given" : "neither is given"),
                   P, "", Cc::law_parameter_invalid, {{"exactly_one_of", json::array({"a_A_m", "mu_r_initial"})}});
    if (hasa) pos("a_A_m");
    else {
      const double v = b.at("mu_r_initial").num();
      if (!(v > 1)) throw pinv("mu_r_initial", v, "> 1");
      doc["mu_r_initial"] = v;
    }
    if (kind == "brillouin") pos("J");
  } else if (kind == "brauer") {
    const double k1 = pos("k1_m_H");
    pos("k2_1_T2");
    const double k3 = b.req_num("k3_m_H");
    if (!(k3 >= 0)) throw pinv("k3_m_H", k3, ">= 0");
    doc["k3_m_H"] = k3;
    if (k1 + k3 >= 1.0 / units::mu0)
      throw lawerr("the brauer law is less permeable than vacuum at B = 0 (k1 + k3 >= 1/mu0)", P,
                   "The initial reluctivity k1 + k3 must be below 1/mu0 = " + Ee::jnum(1.0 / units::mu0) + " m/H; check the units of k1 and k3 (m/H).",
                   Cc::law_below_vacuum, {{"initial_dHdB", k1 + k3}, {"nu_vac", 1.0 / units::mu0}});
  } else if (kind == "marrocco") {
    const double al = pos("alpha");
    pos("tau");
    const double e = b.req_num("epsilon");
    if (!(e > 0 && e < 1)) throw pinv("epsilon", e, "(0, 1)");
    doc["epsilon"] = e;
    const double cc = b.req_num("c");
    doc["c"] = cc;
    if (!(cc > 1 || (cc == 1 && al > 0.5)))
      throw pinv("c", cc,
                 "c > 1, or c = 1 with alpha > 1/2 (with c < 1 the slope returns below the vacuum slope at high field: write the fit "
                 "as an expression law with a range)");
  } else if (kind == "smooth_knee") {
    const double mur = b.req_num("mu_r");
    if (!(mur > 1)) throw pinv("mu_r", mur, "> 1");
    doc["mu_r"] = mur;
    const double Bs = pos("B_sat_T");
    if (b.has("knee_width_T")) {
      const double d = b.at("knee_width_T").num();
      if (!(d > 0 && d < Bs)) throw pinv("knee_width_T", d, "(0, B_sat_T)");
      doc["knee_width_T"] = d;
    }
  } else if (kind == "knee") {
    const double mur = b.req_num("mu_r");
    if (!(mur >= 1)) throw pinv("mu_r", mur, ">= 1");
    doc["mu_r"] = mur;
    const double Bs = pos("B_sat_T");
    const bool given = b.has("allow_c0"), ok = b.boolean("allow_c0", false);
    doc["allow_c0"] = ok;
    const Error e = lawerr("the knee law's differential permeability jumps at B_sat = " + Ee::jnum(Bs) +
                               " T (a C0 law): Newton's method loses its quadratic convergence there and can cycle without damping",
                           ok || !given ? P : P + "/allow_c0",
                           "Use \"smooth_knee\" (C1), or give \"allow_c0\": true to accept the jump.", Cc::law_not_smooth,
                           {{"law", "knee"}, {"jump_at_B_T", Bs}, {"dHdB_below", 1.0 / (units::mu0 * mur)}, {"dHdB_above", 1.0 / units::mu0}});
    if (!ok) throw e;
    warns.push_back(e);
  } else if (kind == "expression") {
    if (!b.has("of")) throw Error("missing required field 'of'", P);
    const Node of = b.at("of");
    if (!of.j.is_array() || of.j.empty()) throw Error("'of' must be a list with the field the law reads", of.path, "Example: [\"B_mag\"].");
    for (size_t i = 0; i < of.j.size(); ++i) {
      const std::string f = of.at(i).str();
      const bool published = f == "T" || f == "p" || f == "B_mag" || f == "H_mag" ||
                             (f.size() > 2 && f.compare(0, 2, "c_") == 0 && is_name(f.substr(2)));
      if (!published) throw Ee::law_unknown_field(f, of.at(i).path);
    }
    if (of.j.size() != 1 || (of.j[0] != "B_mag" && of.j[0] != "H_mag"))
      throw lawerr("a magnetic expression law reads B_mag or H_mag, one field", of.path,
                   "Give \"of\": [\"B_mag\"] (H or nu as a function of B) or [\"H_mag\"] (B or M as a function of H).", Cc::law_not_applicable);
    const std::string field = of.j[0].get<std::string>();
    doc["of"] = json::array({field});
    if (!b.has("gives")) throw Error("missing required field 'gives'", P);
    const std::string gives = b.at("gives").str();
    const std::vector<std::string> valid = field == "B_mag" ? std::vector<std::string>{"H_A_m", "nu_m_H"} : std::vector<std::string>{"B_T", "M_A_m"};
    if (std::find(valid.begin(), valid.end(), gives) == valid.end())
      throw lawerr("unknown gives '" + gives + "'", P + "/gives", "Of " + field + " the law gives " + valid[0] + " or " + valid[1] + ".",
                   Cc::law_unknown_option, {{"option", "gives"}, {"value", gives}, {"valid", valid}});
    doc["gives"] = gives;
    if (!b.has("expr")) throw Error("missing required field 'expr'", P);
    const std::string ex = b.at("expr").str();
    doc["expr"] = ex;
    if (!b.has("range") || !b.at("range").has(field)) throw Ee::range_missing("bh", field, P + "/range");
    const Node rg = b.at("range");
    for (auto it = rg.j.begin(); it != rg.j.end(); ++it)
      if (it.key() != field)
        throw Error("the range of this law lists '" + it.key() + "', which its 'of' does not", P + "/range/" + it.key(),
                    "Remove the entry, or add '" + it.key() + "' to 'of'.");
    const Node rf = rg.at(field);
    if (!rf.j.is_array() || rf.j.size() != 2) throw Error("expected a range [0, max]", rf.path);
    const double r0 = rf.at(size_t(0)).num(), r1 = rf.at(size_t(1)).num();
    if (!(r0 == 0.0 && r1 > 0.0 && std::isfinite(r1)))
      throw lawerr("the range of a magnetic expression law must be [0, x] with x > 0", rf.path, "The law is odd in its argument: give [0, x].",
                   Cc::law_parameter_invalid, {{"parameter", "range"}, {"value", json::array({r0, r1})}, {"valid", "[0, x] with x > 0"}});
    doc["range"] = {{field, json::array({0.0, r1})}};
    const std::string oor = b.str("out_of_range", "saturation");
    if (oor == "clamp")
      throw Ee::law_unknown_option("out_of_range", "clamp", P + "/out_of_range",
                                   "Constant H beyond the range makes the tangent dH/dB zero, so the Newton matrix is singular wherever the field "
                                   "exceeds it; use \"saturation\" or \"error\".");
    if (oor == "approach_to_saturation")
      throw Ee::law_unknown_option("out_of_range", oor, P + "/out_of_range",
                                   "\"approach_to_saturation\" is for tables only: its tail is fitted to the last rows; use \"saturation\" or \"error\".");
    if (oor != "saturation" && oor != "error")
      throw Ee::law_unknown_option("out_of_range", oor, P + "/out_of_range", "Use \"saturation\" or \"error\".");
    doc["out_of_range"] = oor;
    if (ex.size() > 4096)
      throw lawerr("the expression is " + std::to_string(ex.size()) + " characters long; the limit is 4096", P + "/expr",
                   "Shorten the expression, or move constants into 'parameters'.", Cc::law_expression_invalid,
                   {{"length", ex.size()}, {"limit", 4096}});
    c.params = *b.params;
    json locals = json::object();
    if (b.has("parameters")) {
      const Node pn = b.at("parameters");
      if (!pn.j.is_object()) throw Error("expected an object of name: number", pn.path);
      for (auto it = pn.j.begin(); it != pn.j.end(); ++it) {
        if (!is_name(it.key())) throw Error("'" + it.key() + "' is not a parameter name", pn.path + "/" + it.key(), "Use letters, digits and underscores.");
        const double v = pn.at(it.key()).num();
        c.params[it.key()] = v;
        locals[it.key()] = v;
      }
    }
    doc["parameters"] = locals;
    c.out_of_range = oor;
  }
  c.kind = kind;
  c.doc = doc;
  c.where = P;
  c.object = true;
  c.model = "object_table";
  c.curve = curve;
  c.source = doc["source"];
}

void parse_composite(const Node& b, spec::BHCurve& c, std::vector<Error>& warns, int role, const std::string& kind) {
  const std::string P = b.path;
  json doc = {{"law", kind}};
  doc["source"] = b.str("source", "");
  if (kind == "temperature") {
    if (role == 0) b.only({"law", "at_T_K", "curves", "interpolation", "source", "small_signal"});
    else b.only({"law", "at_T_K", "curves", "interpolation", "source"});
    const double T = b.req_num("at_T_K");
    if (!(T > 0)) throw Error("at_T_K must be > 0", P + "/at_T_K");
    const std::string ip = b.str("interpolation", "linear_in_T");
    if (ip != "linear_in_T") throw Ee::law_unknown_option("interpolation", ip, P + "/interpolation", "Use \"linear_in_T\" (the only value).");
    if (!b.has("curves")) throw Error("missing required field 'curves'", P);
    const Node cv = b.at("curves");
    if (!cv.j.is_array() || cv.j.empty()) throw Error("'curves' must be a non-empty list of laws, each with its T_K", cv.path);
    std::vector<double> Ts;
    for (size_t k = 0; k < cv.j.size(); ++k) {
      const Node mk = cv.at(k);
      if (!mk.j.is_object()) throw Error("expected an object", mk.path);
      if (mk.has("law")) {
        const std::string mkind = mk.at("law").str();
        if (mkind == "temperature" || mkind == "effective")
          throw lawerr("a member of a temperature family is a single law: a '" + mkind + "' law is not allowed here", mk.path + "/law",
                       "Use any other kind of law.", Cc::law_not_applicable);
      }
      if (!mk.has("T_K")) throw Error("missing required field 'T_K'", mk.path);
      spec::BHCurve sub;
      parse_law_node(mk, sub, warns, 1);
      const double tk = mk.at("T_K").num();
      if (!Ts.empty() && !(tk > Ts.back()))
        throw lawerr("the T_K of a member (" + Ee::jnum(tk) + " K) is not above the previous member's (" + Ee::jnum(Ts.back()) + " K)",
                     mk.path + "/T_K", "List the curves by increasing temperature.", Cc::law_parameter_invalid,
                     {{"parameter", "T_K"}, {"value", tk}, {"valid", "greater than the previous member's T_K"}});
      Ts.push_back(tk);
      sub.T_K = tk;
      c.members.push_back(std::move(sub));
    }
    if (T < Ts.front() || T > Ts.back())
      throw lawerr("the operating temperature " + Ee::jnum(T) + " K is outside the temperatures of the law's curves (" + Ee::jnum(Ts.front()) +
                       " to " + Ee::jnum(Ts.back()) + " K): the law is not extrapolated in temperature",
                   P + "/at_T_K", "Add a curve at or beyond " + Ee::jnum(T) + " K.", Cc::law_temperature_out_of_range,
                   {{"at_T_K", T}, {"T_K_min", Ts.front()}, {"T_K_max", Ts.back()}, {"members_T_K", Ts}});
    doc["at_T_K"] = T;
    doc["interpolation"] = ip;
  } else {  // effective
    b.only({"law", "of_law", "method", "sinusoidal", "range", "out_of_range", "source", "small_signal"});
    if (!b.has("of_law")) throw Error("missing required field 'of_law'", P);
    const Node ol = b.at("of_law");
    if (!ol.j.is_object()) throw Error("expected an object", ol.path);
    if (ol.has("law") && ol.at("law").str() == "effective")
      throw lawerr("the base of an effective curve is a single law or a temperature family: an 'effective' law is not allowed here",
                   ol.path + "/law", "Use any other kind of law.", Cc::law_not_applicable);
    if (!b.has("method")) throw Error("missing required field 'method'", P);
    const std::string me = b.at("method").str();
    if (me != "simple_energy" && me != "average_energy" && me != "first_harmonic")
      throw Ee::law_unknown_option("method", me, P + "/method", "Use \"simple_energy\", \"average_energy\" or \"first_harmonic\".");
    if (!b.has("sinusoidal")) throw Error("missing required field 'sinusoidal'", P);
    const std::string si = b.at("sinusoidal").str();
    if (si != "H" && si != "B") throw Ee::law_unknown_option("sinusoidal", si, P + "/sinusoidal", "Use \"H\" or \"B\".");
    const std::string oor = b.str("out_of_range", "saturation");
    if (oor != "saturation" && oor != "error") throw Ee::law_unknown_option("out_of_range", oor, P + "/out_of_range", "Use \"saturation\" or \"error\".");
    spec::BHCurve sub;
    parse_law_node(ol, sub, warns, 2);
    if (b.has("range")) {
      const Node rg = b.at("range");
      if (!rg.j.is_object() || !rg.has("B_mag"))
        throw Ee::range_missing("bh", "B_mag", P + "/range");
      for (auto it = rg.j.begin(); it != rg.j.end(); ++it)
        if (it.key() != "B_mag")
          throw Error("the range of this law lists '" + it.key() + "', which it does not read", P + "/range/" + it.key(), "An effective curve reads B_mag.");
      const Node rf = rg.at("B_mag");
      if (!rf.j.is_array() || rf.j.size() != 2) throw Error("expected a range [0, max]", rf.path);
      const double r0 = rf.at(size_t(0)).num(), r1 = rf.at(size_t(1)).num();
      if (!(r0 == 0.0 && r1 > 0.0 && std::isfinite(r1)))
        throw lawerr("the range of an effective curve must be [0, b] with b > 0", rf.path, "", Cc::law_parameter_invalid,
                     {{"parameter", "range"}, {"value", json::array({r0, r1})}, {"valid", "[0, b] with b > 0"}});
      doc["range"] = {{"B_mag", json::array({0.0, r1})}};
    } else if (!std::isfinite((sub.law ? sub.law->range().B_max_T : sub.data_end_T))) {
      throw Ee::range_missing("bh", "B_mag", P + "/range");
    }
    doc["method"] = me;
    doc["sinusoidal"] = si;
    doc["out_of_range"] = oor;
    c.out_of_range = oor;
    c.members.push_back(std::move(sub));
  }
  c.kind = kind;
  c.doc = doc;
  c.where = P;
  c.object = true;
  c.model = "object_table";
  c.source = doc["source"];
}

void parse_law_node(const Node& b, spec::BHCurve& c, std::vector<Error>& warns, int role) {
  if (!b.has("law")) throw Error("missing required field 'law'", b.path);
  const std::string kind = b.at("law").str();
  const std::vector<std::string> kinds = magnetic_law_kinds();
  if (std::find(kinds.begin(), kinds.end(), kind) == kinds.end()) throw Ee::magnetic_unknown_kind(kind, b.path + "/law", kinds);
  if (role != 0 && kind == "plugin")
    throw lawerr("a plug-in law is a material's whole law: it cannot be a member of a temperature family or the base of an "
                 "effective curve",
                 b.path + "/law", "Give the family or the curve to the plug-in itself, or use another kind of law here.",
                 Cc::law_not_applicable);
  if (role == 1 && (kind == "temperature" || kind == "effective"))
    throw lawerr("a member of a temperature family is a single law: a '" + kind + "' law is not allowed here", b.path + "/law",
                 "Use any other kind of law.", Cc::law_not_applicable);
  if (role == 2 && kind == "effective")
    throw lawerr("the base of an effective curve is a single law or a temperature family: an 'effective' law is not allowed here",
                 b.path + "/law", "Use any other kind of law.", Cc::law_not_applicable);
  if (kind == "table") {
    check_at_T_K(b, role == 1);
    const json empty = json::object();
    const Node parent{empty, b.path, b.params};
    Material scratch;
    parse_magnetic_law(parent, scratch, &b);
    c = scratch.bh;
    c.where = b.path;
    for (const Error& w : scratch.bh.warnings) warns.push_back(w);
    c.warnings.clear();
    return;
  }
  if (kind == "temperature" || kind == "effective") parse_composite(b, c, warns, role, kind);
  else parse_analytic(b, c, warns, role, kind);
  std::vector<Error> own;
  c.law = bhlaws::build(c, own);
  for (const Error& w : own) warns.push_back(w);
  const json det = c.law->report().details;
  if (det.contains("out_of_range") && det.at("out_of_range").is_string()) c.out_of_range = det.at("out_of_range").get<std::string>();
  // a plausibility limit of the initial permeability or the saturation polarization (not for an effective curve, whose
  // polarization is the energy methods' definition; its base law is checked)
  const double mu_r_i = 1.0 / (units::mu0 * c.law->nu0());
  const double Jsat = det.at("J_saturation_T").get<double>();
  if (kind != "effective" && (mu_r_i > 2e6 || Jsat > 4.0)) {
    json ex = json::array();
    if (mu_r_i > 2e6) ex.push_back("mu_r_initial");
    if (Jsat > 4.0) ex.push_back("J_saturation_T");
    warns.push_back(Ee::magnetic_units_suspect({{"mu_r_initial", mu_r_i}, {"J_saturation_T", Jsat}, {"exceeded", ex},
                                                {"limits", {{"mu_r_initial", 2e6}, {"J_max_T", 4.0}}}},
                                               b.path, "law"));
  }
}

}  // namespace

namespace {

// "bh": {"law": "plugin", "library": ..., "parameters": {...}, "sha256": ..., "source": ...}. Records and loads nothing: the
// library is loaded and checked by a solve with plug-ins enabled (decided there, as is the material's mu_r).
void parse_plugin_law(const Node& n, Material& m, const Node& b) {
  namespace E = axmp::model::msg;
  for (const char* k : {"B", "H", "B_sat"})
    if (n.has(k))
      throw E::magnetic_not_applicable(std::string("'") + k + "' belongs to the string forms of 'bh'; an object 'bh' holds its own data",
                                       n.path + "/" + k, "Remove it: the plug-in defines the material's law.");
  b.only({"law", "library", "parameters", "sha256", "curve", "source", "small_signal"});
  if (!b.has("library")) throw Error("missing required field 'library'", b.path, "Give the path of the plug-in's shared library.");
  const Node lib = b.at("library");
  if (!lib.j.is_string()) throw Error("'library' must be a string: the path of the plug-in's shared library", lib.path);
  const std::string library = lib.j.get<std::string>();
  if (library.empty()) throw Error("'library' is empty: give the path of the plug-in's shared library", lib.path);
  json params = json::object();
  if (b.has("parameters")) {
    const Node P = b.at("parameters");
    if (!P.j.is_object())
      throw Error("'parameters' must be an object: the plug-in law's parameters, passed to it as given", P.path);
    params = P.j;
  }
  json doc = {{"law", "plugin"}, {"library", library}, {"parameters", params}};
  json summary = doc;
  if (b.has("sha256")) {
    const Node S = b.at("sha256");
    std::string sha = S.j.is_string() ? S.j.get<std::string>() : std::string();
    bool ok = sha.size() == 64;
    for (char& c : sha) {
      ok = ok && std::isxdigit(static_cast<unsigned char>(c));
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (!ok)
      throw Error("'sha256' must be the library's SHA-256: 64 hexadecimal digits", S.path,
                  "Give the digest of the library file (sha256sum), or remove the key.");
    doc["sha256"] = sha;
    summary["sha256"] = sha;
  }
  // what the data are (the same key and meaning as for every object law; the small-signal model reads it)
  const std::string curve = b.str("curve", "unknown");
  if (curve != "anhysteretic" && curve != "initial" && curve != "normal" && curve != "unknown")
    throw axmp::model::msg::law_unknown_option("curve", curve, b.path + "/curve",
                                               "Use \"anhysteretic\", \"initial\", \"normal\" or \"unknown\".");
  doc["curve"] = curve;
  summary["curve"] = curve;
  std::string source;
  if (b.has("source")) {
    source = b.at("source").str();
    doc["source"] = source;
    summary["source"] = source;
  }
  summary["status"] = "deferred";
  m.bh = BHCurve{};
  m.bh.curve = curve;
  m.bh.kind = "plugin";
  m.bh.model = "plugin";
  m.bh.object = true;
  m.bh.doc = doc;
  m.bh.where = b.path;
  m.bh.source = source;
  m.bh.summary = summary;
  m.bh.data_end_T = std::numeric_limits<double>::infinity();
  m.bh.plugin_mu_r = n.has("mu_r") ? n.at("mu_r").num() : std::numeric_limits<double>::quiet_NaN();
}

}  // namespace

void parse_magnetic_law(const Node& n, Material& m, const Node* bnode) {
  namespace C = axmp::model::codes;
  namespace E = axmp::model::msg;
  const Node b = bnode ? *bnode : n.at("bh");
  if (!bnode && b.has("law") && b.j.at("law").is_string() && b.j.at("law").get<std::string>() == "plugin") {
    parse_plugin_law(n, m, b);
    return;
  }
  const std::vector<std::string> kinds = magnetic_law_kinds();
  // the analytic, expression, temperature and effective kinds are read by their own parser
  if (b.has("law") && b.j.at("law").is_string()) {
    const std::string k0 = b.j.at("law").get<std::string>();
    if (k0 != "table" && std::find(kinds.begin(), kinds.end(), k0) != kinds.end()) {
      if (!bnode)
        for (const char* k : {"B", "H", "B_sat"})
          if (n.has(k))
            throw E::magnetic_not_applicable(std::string("'") + k + "' belongs to the string forms of 'bh'; an object 'bh' holds its own data",
                                             n.path + "/" + k, "Remove it: the law's data are in the object.");
      std::vector<Error> warns;
      parse_law_node(b, m.bh, warns, 0);
      const bhlaws::ObjectLaw* unused = nullptr;
      (void)unused;
      const BHLaw& law = *m.bh.law;
      const double mu_r_initial = 1.0 / (units::mu0 * law.nu0());
      if (n.has("mu_r")) {
        const double given = n.at("mu_r").num();
        const double rel = std::fabs(given / mu_r_initial - 1.0);
        if (rel > 0.1) throw E::magnetic_initial_slope_mismatch(given, mu_r_initial, rel, n.path + "/mu_r");
      }
      m.mu_r = mu_r_initial;
      m.bh.data_end_T = law.range().B_max_T;
      const json det = law.report().details;
      m.bh.summary = json{{"law", k0}};
      for (auto it = det.begin(); it != det.end(); ++it) m.bh.summary[it.key()] = it.value();
      m.bh.warnings = warns;
      return;
    }
  }
  if (bnode) b.only({"law", "H_A_m", "B_T", "M_A_m", "J_T", "resolution", "repair", "curve", "interpolation", "out_of_range",
                     "Ms_A_m", "T_K", "at_T_K", "source"});
  else b.only({"law", "H_A_m", "B_T", "M_A_m", "J_T", "resolution", "repair", "curve", "interpolation", "out_of_range",
               "Ms_A_m", "T_K", "at_T_K", "source", "small_signal"});
  if (!b.has("law")) throw Error("missing required field 'law'", b.path);
  const std::string kind = b.at("law").str();
  if (std::find(kinds.begin(), kinds.end(), kind) == kinds.end())
    throw E::magnetic_unknown_kind(kind, b.path + "/law", kinds);
  // the keys of the string forms have no meaning beside an object
  if (!bnode)
    for (const char* k : {"B", "H", "B_sat"})
      if (n.has(k))
        throw E::magnetic_not_applicable(std::string("'") + k + "' belongs to the string forms of 'bh'; an object 'bh' holds its own data",
                                         n.path + "/" + k, "Remove it: the table's rows are in the object (H_A_m and B_T, M_A_m or J_T).");
  if (!bnode) check_at_T_K(b, false);
  if (!b.has("H_A_m")) throw Error("missing required field 'H_A_m'", b.path);
  std::vector<std::string> cols;
  for (const char* k : {"B_T", "M_A_m", "J_T"})
    if (b.has(k)) cols.push_back(k);
  if (cols.size() != 1)
    throw E::magnetic_table_invalid(cols.empty() ? "a B-H table needs a second column: B_T, M_A_m or J_T, none is given"
                                                 : "a B-H table has exactly one second column; this one has " + cols[0] + " and " + cols[1],
                                    b.path, "Give exactly one of B_T (flux density, T), M_A_m (magnetization, A/m) and J_T (polarization mu0 M, T).");
  const std::string col = cols[0];
  auto numbers = [&](const std::string& key) {
    const Node a = b.at(key);
    if (!a.j.is_array()) throw Error("'" + key + "' must be a list of numbers", a.path);
    std::vector<double> v;
    for (size_t i = 0; i < a.j.size(); ++i) {
      v.push_back(a.at(i).num());
      if (!std::isfinite(v.back())) throw E::magnetic_table_invalid("not a finite number", a.at(i).path);
    }
    return v;
  };
  std::vector<double> H = numbers("H_A_m"), V = numbers(col);
  if (H.size() != V.size())
    throw E::magnetic_table_invalid("the table has " + std::to_string(H.size()) + " values of H_A_m and " + std::to_string(V.size()) +
                                        " of " + col,
                                    b.path + "/" + col, "The columns of a table have one value per row.");
  // the options
  const std::string interpolation = b.str("interpolation", "monotone_cubic");
  if (interpolation == "linear")
    throw E::law_unknown_option("interpolation", "linear", b.path + "/interpolation",
                                "A piecewise-linear table has a differential permeability that jumps at every row, which breaks "
                                "Newton's quadratic convergence; use \"monotone_cubic\" (the only value).");
  if (interpolation != "monotone_cubic")
    throw E::law_unknown_option("interpolation", interpolation, b.path + "/interpolation", "Use \"monotone_cubic\".");
  const std::string out_of_range = b.str("out_of_range", "saturation");
  if (out_of_range == "clamp")
    throw E::law_unknown_option("out_of_range", "clamp", b.path + "/out_of_range",
                                "Constant H beyond the data makes the tangent dH/dB zero, so the Newton matrix is singular wherever the "
                                "field exceeds the table; use \"saturation\", \"approach_to_saturation\" or \"error\".");
  if (out_of_range != "saturation" && out_of_range != "approach_to_saturation" && out_of_range != "error")
    throw E::law_unknown_option("out_of_range", out_of_range, b.path + "/out_of_range",
                                "Use \"saturation\", \"approach_to_saturation\" or \"error\".");
  const std::string repair = b.str("repair", "");
  if (b.has("repair") && repair != "monotone_fit")
    throw E::law_unknown_option("repair", repair, b.path + "/repair", "Use \"monotone_fit\".");
  const std::string curve = b.str("curve", "unknown");
  if (curve != "anhysteretic" && curve != "initial" && curve != "normal" && curve != "unknown")
    throw E::law_unknown_option("curve", curve, b.path + "/curve", "Use \"anhysteretic\", \"initial\", \"normal\" or \"unknown\".");
  double Ms = 0.0;
  if (b.has("Ms_A_m")) {
    if (out_of_range != "approach_to_saturation")
      throw E::magnetic_not_applicable("Ms_A_m is the saturation magnetization of out_of_range \"approach_to_saturation\"",
                                       b.path + "/Ms_A_m", "Give out_of_range \"approach_to_saturation\", or remove Ms_A_m.");
    Ms = b.at("Ms_A_m").num();
    if (!(Ms > 0.0)) throw E::magnetic_table_invalid("Ms_A_m must be > 0 (A/m)", b.path + "/Ms_A_m");
  }
  double T_K = 0.0;
  if (b.has("T_K")) {
    T_K = b.at("T_K").num();
    if (!(T_K > 0.0)) throw Error("T_K must be > 0", b.path + "/T_K");
  }
  // the resolution of each column: the absolute size below which a difference is noise
  double resH = 0.0, resV = 0.0;
  for (double h : H) resH = std::max(resH, std::fabs(h));
  for (double v : V) resV = std::max(resV, std::fabs(v));
  resH *= 1e-3;
  resV *= 1e-3;
  if (b.has("resolution")) {
    const Node r = b.at("resolution");
    if (!r.j.is_object()) throw Error("expected an object", r.path);
    for (auto it = r.j.begin(); it != r.j.end(); ++it) {
      if (it.key() != "H_A_m" && it.key() != col)
        throw E::magnetic_table_invalid("'resolution' names '" + it.key() + "', which is not a column of this table", r.path + "/" + it.key(),
                                        "The columns of this table are H_A_m and " + col + ".");
      const double x = r.at(it.key()).num();
      if (!(x >= 0.0)) throw E::magnetic_table_invalid("a resolution must be >= 0", r.path + "/" + it.key());
      (it.key() == "H_A_m" ? resH : resV) = x;
    }
  }
  // the rows: the first quadrant, at least two rows above H = 0
  for (size_t i = 0; i < H.size(); ++i)
    if (H[i] < 0.0)
      throw E::magnetic_table_invalid("a B-H table is the first quadrant: H_A_m must be >= 0 (the law is odd, H(-B) = -H(B))",
                                      b.path + "/H_A_m/" + std::to_string(i));
  int npos = 0;
  for (double h : H) npos += h > 0.0;
  if (npos < 2) throw E::magnetic_table_invalid("a B-H table needs at least two rows with H > 0", b.path + "/H_A_m", "Add rows.");
  if (H[0] == 0.0) {
    if (std::fabs(V[0]) > resV)
      throw E::magnetic_table_invalid("a soft-magnetic law passes through the origin; the table gives " + col + " = " + E::jnum(V[0]) +
                                          " at H = 0 (remanence is not modelled by a single-valued soft law)",
                                      b.path + "/" + col + "/0", "Start the table at (0, 0), or at the first row with H > 0.");
    V[0] = 0.0;
  }
  json rows = json::array();
  for (size_t i = 1; i < H.size(); ++i)
    if (!(H[i] > H[i - 1])) rows.push_back(i);
  if (!rows.empty()) throw E::magnetic_not_monotone("H_A_m", rows, b.path + "/H_A_m");
  if (col == "B_T" && repair.empty()) {  // with "repair" the check of M decides
    double run = V[0], fall = 0.0;
    for (size_t i = 1; i < V.size(); ++i) {
      if (V[i] < run - resV) rows.push_back(i);
      fall = std::max(fall, run - V[i]);
      run = std::max(run, V[i]);
    }
    if (!rows.empty()) throw E::magnetic_not_monotone("B_T", rows, b.path + "/B_T", fall);
  }
  // the magnetization M of every row, and its resolution
  const double mu0 = units::mu0;
  std::vector<double> M(H.size());
  for (size_t i = 0; i < H.size(); ++i) M[i] = col == "B_T" ? V[i] / mu0 - H[i] : (col == "M_A_m" ? V[i] : V[i] / mu0);
  const double resM = col == "B_T" ? resV / mu0 + resH : (col == "M_A_m" ? resV : resV / mu0);
  const bool origin_added = H[0] != 0.0;
  if (origin_added) {
    H.insert(H.begin(), 0.0);
    M.insert(M.begin(), 0.0);
  }
  const int off = origin_added ? 1 : 0;  // the user's row j is the table's row j + off
  // below vacuum: the fall of M below its running maximum
  double running = -std::numeric_limits<double>::infinity(), D = 0.0;
  json fall_rows = json::array(), fall_values = json::array(), any_fall = json::array();
  for (size_t j = 0; j < M.size(); ++j) {
    const double dj = running - M[j];
    if (dj > 0.0) any_fall.push_back(static_cast<int>(j) - off);
    if (dj > resM * (1.0 + 1e-12)) {
      fall_rows.push_back(static_cast<int>(j) - off);
      fall_values.push_back(dj);
    }
    D = std::max(D, dj);
    running = std::max(running, M[j]);
  }
  int flat0 = 0;
  for (size_t j = 0; j + 1 < M.size(); ++j) flat0 += M[j + 1] == M[j];
  json below = {{"result", "passed"}, {"largest_drop_A_m", D}, {"resolution_A_m", resM}, {"rows_changed", 0}, {"flat_segments", flat0}};
  // the smallest resolution of the second column that accepts the table at this resolution of H
  const double needed = col == "B_T" ? mu0 * (D - resH) : (col == "M_A_m" ? D : mu0 * D);
  const bool beyond = D > resM * (1.0 + 1e-12);
  if (beyond && repair.empty())
    throw E::magnetic_below_vacuum(D, fall_rows, fall_values, resM, col, needed, b.path);
  if (D > 0.0) {
    std::vector<double> fit = isotonic_fit(M);
    double change = 0.0;
    for (size_t j = 0; j < M.size(); ++j) {
      fit[j] = std::max(fit[j], 0.0);
      change = std::max(change, std::fabs(fit[j] - M[j]));
    }
    int changed = 0;
    for (size_t j = static_cast<size_t>(off); j < M.size(); ++j) changed += fit[j] != M[j];
    int flat = 0;
    for (size_t j = 0; j + 1 < fit.size(); ++j) flat += fit[j + 1] == fit[j];
    M = fit;
    below["result"] = beyond ? "repaired" : "within_resolution";
    below["largest_change_A_m"] = change;
    below["rows"] = beyond ? fall_rows : any_fall;
    below["rows_changed"] = changed;
    below["flat_segments"] = flat;
    if (beyond)
      m.bh.warnings.push_back(E::magnetic_below_vacuum_repaired(D, change, fall_rows, resM, col, needed, b.path));
    else if (changed > std::max(3.0, 0.1 * static_cast<double>(V.size())))
      m.bh.warnings.push_back(E::magnetic_fit_changed_many(changed, static_cast<int>(V.size()), flat, change, resM, b.path));
  }
  if (!(M.back() > resM))
    throw E::magnetic_table_invalid("the table has no magnetization (B = mu0 H within its resolution)", b.path + "/" + col,
                                    "Use kind \"linear\" with mu_r 1 for a material without magnetization.");
  m.bh.model = "object_table";
  m.bh.object = true;
  m.bh.input = col;
  m.bh.rows_H = H;
  m.bh.rows_M = M;
  m.bh.origin_added = origin_added;
  m.bh.user_rows = static_cast<int>(V.size());
  m.bh.out_of_range = out_of_range;
  m.bh.curve = curve;
  m.bh.source = b.str("source", "");
  m.bh.Ms_A_m = Ms;
  m.bh.T_K = T_K;
  if (b.has("at_T_K")) m.bh.at_T_K = b.at("at_T_K").num();
  m.bh.below_vacuum = below;
  // the law, built once here for the checks, mu_r and the report (every engine builds the same bits from the same rows)
  const MagnetizationTableBH law(m.bh);
  if (!law.resampled())
    throw E::magnetic_table_invalid("the table could not be resampled: its interpolant cannot be followed by a monotone cubic of H "
                                    "against B within the bound",
                                    b.path, "Thin or smooth the table, or give its noise as 'resolution'.");
  if (!law.tail_admissible()) {
    const json det = {{"Ms_A_m", law.tail_Ms()}, {"M_last_A_m", law.last_magnetization()}, {"a_A_m", law.tail_a()}, {"b_A2_m2", law.tail_b()}};
    if (Ms > 0.0)
      throw E::magnetic_table_invalid("the approach-to-saturation tail cannot be matched to the last row with this Ms_A_m (it needs Ms_A_m "
                                      "above the last magnetization and a non-negative a, so that M stays non-decreasing)",
                                      b.path + "/Ms_A_m", "Give a larger Ms_A_m, or use out_of_range \"saturation\".", det);
    throw E::magnetic_table_invalid("the approach-to-saturation tail fitted to the last rows is not admissible (its saturation magnetization is "
                                    "below the last row's, or its 1/H term is negative)",
                                    b.path + "/out_of_range", "Give Ms_A_m, or use out_of_range \"saturation\".", det);
  }
  const double mu_r_initial = 1.0 / (mu0 * law.nu0());
  if (n.has("mu_r")) {
    const double given = n.at("mu_r").num();
    const double rel = std::fabs(given / mu_r_initial - 1.0);
    if (rel > 0.1) throw E::magnetic_initial_slope_mismatch(given, mu_r_initial, rel, n.path + "/mu_r");
  }
  m.mu_r = mu_r_initial;
  m.bh.data_end_T = law.range().B_max_T;
  const json det = law.report().details;
  m.bh.summary = json{{"law", "table"}};
  for (auto it = det.begin(); it != det.end(); ++it) m.bh.summary[it.key()] = it.value();
  // the warnings of the finished law
  const json& us = det.at("checks").at("units_suspect");
  if (us.at("result") == "warning") {
    json d = {{"mu_r_initial", us.at("mu_r_initial")}, {"J_max_T", us.at("J_max_T")}, {"limits", us.at("limits")}, {"exceeded", us.at("exceeded")}};
    if (!us.at("J_saturation_T").is_null()) d["J_saturation_T"] = us.at("J_saturation_T");
    m.bh.warnings.push_back(E::magnetic_units_suspect(d, b.path));
  }
  const json& eb = det.at("checks").at("ends_before_saturation");
  if (eb.at("result") == "warning") {
    json d = {{"mu_r_differential_last", eb.at("mu_r_differential_last")}, {"log_slope_last", eb.at("log_slope_last")},
              {"limits", eb.at("limits")}, {"exceeded", eb.at("exceeded")}, {"B_data_max_T", law.range().B_max_T},
              {"H_data_max_A_m", H.back()}, {"out_of_range", out_of_range}};
    std::string how;
    if (out_of_range == "approach_to_saturation") {
      how = "M = Ms (1 - a/H - b/H^2) with Ms = " + E::jnum(law.tail_Ms()) + " A/m";
    } else {
      d["J_continued_T"] = law.J_continued_T();
      how = "M held at a polarization of " + E::jnum(law.J_continued_T()) + " T";
    }
    m.bh.warnings.push_back(E::magnetic_ends_before_saturation(law.range().B_max_T, eb.at("mu_r_differential_last").get<double>(),
                                                               eb.at("log_slope_last").get<double>(), how, d, b.path));
  }
  const bool zero_slope = det.at("zero_initial_slope").get<bool>();
  const double fraction = det.at("first_row_fraction").get<double>();
  if (zero_slope || fraction > 0.1)
    m.bh.warnings.push_back(E::magnetic_initial_slope_undetermined(
        {{"mu_r_initial", mu_r_initial}, {"mu_r_first_row", det.at("mu_r_first_row")}, {"first_row_fraction", fraction}, {"limit", 0.1},
         {"reason", zero_slope ? "zero_initial_slope" : "first_row_beyond_linear_range"}},
        b.path));
}

namespace {

// One table of reversible permeability data (bh.small_signal.mu_r_parallel or mu_r_transverse): its shape, its axes
// (frequencies > 0 and fields >= 0, both increasing), passivity (im >= 0 in the engines' e^{-i omega t} convention) and a
// positive real part in the lowest-frequency row, which the quasi-static pickup problems use.
PermeabilityTable parse_permeability_table(const Node& t) {
  namespace E = axmp::model::msg;
  t.only({"f_Hz", "B_T", "re", "im"});
  for (const char* k : {"f_Hz", "B_T", "re", "im"})
    if (!t.has(k))
      throw Error(std::string("missing required field '") + k + "'", t.path,
                  "A table of reversible permeability has rows f_Hz (Hz), columns B_T (the static |B|, T) and the "
                  "relative permeability re + i im at each (row, column).");
  auto axis = [&](const char* key, bool positive) {
    const Node a = t.at(key);
    if (!a.j.is_array() || a.j.empty()) throw E::magnetic_table_invalid(std::string("'") + key + "' must be a non-empty list of numbers", a.path);
    std::vector<double> v;
    for (size_t i = 0; i < a.j.size(); ++i) {
      v.push_back(a.at(i).num());
      if (!std::isfinite(v.back()) || (positive ? !(v.back() > 0.0) : !(v.back() >= 0.0)))
        throw E::magnetic_table_invalid(positive ? "a frequency must be a finite number > 0 (Hz)" : "a field must be a finite number >= 0 (T)",
                                        a.at(i).path);
      if (i > 0 && !(v[i] > v[i - 1]))
        throw E::magnetic_table_invalid(std::string("the values of '") + key + "' must increase", a.at(i).path);
    }
    return v;
  };
  PermeabilityTable out;
  out.f_Hz = axis("f_Hz", true);
  out.B_T = axis("B_T", false);
  auto values = [&](const char* key) {
    const Node a = t.at(key);
    const std::string shape = std::to_string(out.f_Hz.size()) + " rows (one per f_Hz) of " + std::to_string(out.B_T.size()) +
                              " values (one per B_T)";
    if (!a.j.is_array() || a.j.size() != out.f_Hz.size())
      throw E::magnetic_table_invalid(std::string("'") + key + "' must be a list of " + shape, a.path);
    std::vector<std::vector<double>> v(out.f_Hz.size());
    for (size_t i = 0; i < a.j.size(); ++i) {
      const Node row = a.at(i);
      if (!row.j.is_array() || row.j.size() != out.B_T.size())
        throw E::magnetic_table_invalid(std::string("'") + key + "' must be a list of " + shape, row.path);
      for (size_t k = 0; k < row.j.size(); ++k) {
        v[i].push_back(row.at(k).num());
        if (!std::isfinite(v[i].back())) throw E::magnetic_table_invalid("not a finite number", row.at(k).path);
      }
    }
    return v;
  };
  out.re = values("re");
  out.im = values("im");
  json gain = json::array(), low = json::array();
  for (size_t i = 0; i < out.im.size(); ++i)
    for (size_t k = 0; k < out.im[i].size(); ++k)
      if (out.im[i][k] < 0.0) gain.push_back({i, k});
  if (!gain.empty())
    throw E::magnetic_table_invalid(
        "reversible permeability data with a negative imaginary part at (row, column) " + gain.dump() +
            ": an active material (a gain); in the engines' time convention e^{-i omega t} a passive material has im >= 0",
        t.path + "/im",
        "Data written for e^{+j omega t} as mu' - j mu'' are entered as re = mu', im = mu'' (>= 0).",
        json{{"rows", gain}});
  // lossless data whose real part changes sign (or is zero) between neighbouring rows or columns: the interpolant passes
  // through mu = 0 there, where the full-wave operator is singular
  json crossing = json::array();
  for (size_t i = 0; i < out.re.size() && crossing.empty(); ++i)
    for (size_t k = 0; k < out.re[i].size() && crossing.empty(); ++k) {
      auto lossless_pair = [&](size_t i2, size_t k2) {
        return out.im[i][k] == 0.0 && out.im[i2][k2] == 0.0 && out.re[i][k] * out.re[i2][k2] <= 0.0;
      };
      if (lossless_pair(i, k)) crossing = {{i, k}};  // mu = 0 at a row
      else if (i + 1 < out.re.size() && lossless_pair(i + 1, k)) crossing = {{i, k}, {i + 1, k}};
      else if (k + 1 < out.re[i].size() && lossless_pair(i, k + 1)) crossing = {{i, k}, {i, k + 1}};
    }
  if (!crossing.empty())
    throw E::magnetic_table_invalid(
        "lossless reversible permeability data whose real part changes sign (or is zero) between the (row, column) "
        "entries " + crossing.dump() + ": their interpolant passes through mu = 0 there, where the full-wave operator is "
        "singular",
        t.path + "/re",
        "Give the loss (im > 0) at those rows, as measured data near a resonance have, or rows that resolve the "
        "crossing with its loss.",
        json{{"rows", crossing}});
  for (size_t k = 0; k < out.re[0].size(); ++k)
    if (!(out.re[0][k] > 0.0)) low.push_back({0, k});
  if (!low.empty())
    throw E::magnetic_table_invalid(
        "the real part of the reversible permeability must be > 0 in the lowest-frequency row, which the quasi-static "
        "pickup problems use; it is not at (row, column) " + low.dump(),
        t.path + "/re", "Give the relative permeability (dimensionless, about 1 and above), not mu' in H/m.",
        json{{"rows", low}});
  return out;
}

// bh.small_signal of an object law: the model of the quasi-static pickup problems and, for "reversible", its data.
// Fills c.small_signal_*, c.mu_r_parallel/transverse and the summary that `resolve` shows.
void parse_small_signal(const Node& bh, BHCurve& c) {
  namespace E = axmp::model::msg;
  if (bh.has("small_signal")) {
    const Node s = bh.at("small_signal");
    s.only({"model", "mu_r_parallel", "mu_r_transverse"});
    if (s.has("model")) {
      const std::string model = s.at("model").str();
      const std::vector<std::string> valid = E::small_signal_models();
      if (std::find(valid.begin(), valid.end(), model) == valid.end())
        throw E::small_signal_unknown_model(model, s.path + "/model");
      c.small_signal_model = model;
      c.small_signal_given = true;
    }
    const bool reversible = c.small_signal_model == "reversible";
    for (const char* k : {"mu_r_parallel", "mu_r_transverse"}) {
      if (!reversible && s.has(k))
        throw E::magnetic_not_applicable(std::string("reversible permeability data (") + k + ") apply to the small-signal model "
                                         "\"reversible\" only; this law's model is \"" + c.small_signal_model + "\"",
                                         s.path + "/" + k, "Give \"model\": \"reversible\", or remove mu_r_parallel and mu_r_transverse.");
      if (reversible && !s.has(k))
        throw Error(std::string("missing required field '") + k + "'", s.path,
                    "The model \"reversible\" needs the relative permeability along (mu_r_parallel) and across "
                    "(mu_r_transverse) the static field.");
    }
    if (reversible) {
      c.mu_r_parallel = parse_permeability_table(s.at("mu_r_parallel"));
      c.mu_r_transverse = parse_permeability_table(s.at("mu_r_transverse"));
      // at zero bias an isotropic material has no direction: the two tables agree there (the first column, which also
      // holds below it), at every frequency of either table (linear in f between rows, constant beyond them)
      auto at_zero = [](const PermeabilityTable& t, double f, bool im) {
        const std::vector<std::vector<double>>& v = im ? t.im : t.re;
        const std::vector<double>& x = t.f_Hz;
        if (x.size() == 1 || f <= x.front()) return v.front()[0];
        if (f >= x.back()) return v.back()[0];
        const size_t k = static_cast<size_t>(std::upper_bound(x.begin(), x.end(), f) - x.begin());
        const double w = (f - x[k - 1]) / (x[k] - x[k - 1]);
        return v[k - 1][0] + w * (v[k][0] - v[k - 1][0]);
      };
      std::vector<double> fs = c.mu_r_parallel.f_Hz;
      fs.insert(fs.end(), c.mu_r_transverse.f_Hz.begin(), c.mu_r_transverse.f_Hz.end());
      std::sort(fs.begin(), fs.end());
      for (double f : fs) {
        const double pr = at_zero(c.mu_r_parallel, f, false), pi = at_zero(c.mu_r_parallel, f, true);
        const double tr = at_zero(c.mu_r_transverse, f, false), ti = at_zero(c.mu_r_transverse, f, true);
        if (std::hypot(pr - tr, pi - ti) > 1e-6 * std::max(std::hypot(pr, pi), std::hypot(tr, ti)))
          throw E::reversible_zero_bias(f, pr, tr, s.path + "/mu_r_transverse/re");
      }
    }
  }
  c.summary["small_signal"] = {{"model", c.small_signal_model}, {"source", c.small_signal_given ? "given" : "default"}};
}

}  // namespace

Material parse_material(const std::string& name, const Node& n) {
  n.only({"kind", "mu_r", "eps_r", "tan_delta", "sigma_S_m", "bh", "B_sat", "B", "H", "density", "warm", "cost_per_kg",
          "rf", "mechanical", "thermal"});
  Material m;
  m.name = name;
  const std::string k = n.req_str("kind");
  const std::optional<MaterialKind> kind = material_kind_of(k);
  if (!kind)
    throw Error("unknown material kind '" + k + "'", n.path + "/kind",
                "Use vacuum, linear, soft_magnetic (a nonlinear B-H law; its older name iron is accepted too), "
                "superconductor or conductor.");
  m.kind = *kind;
  m.kind_spelling = k;
  m.mu_r = n.num("mu_r", m.kind == MaterialKind::Iron ? 1000.0 : 1.0);
  if (!(m.mu_r >= 1.0)) throw Error("mu_r must be >= 1", n.path + "/mu_r");
  m.eps_r = n.num("eps_r", 1.0);
  if (!(m.eps_r >= 1.0)) throw Error("eps_r must be >= 1", n.path + "/eps_r");
  m.tan_delta = n.num("tan_delta", 0.0);
  if (!(m.tan_delta >= 0.0)) throw Error("tan_delta must be >= 0", n.path + "/tan_delta");
  m.sigma_S_m = n.num("sigma_S_m", 0.0);
  if (!(m.sigma_S_m >= 0.0)) throw Error("sigma_S_m must be >= 0", n.path + "/sigma_S_m");
  if (m.sigma_S_m > 0 && (m.kind == MaterialKind::Superconductor || m.kind == MaterialKind::Conductor))
    throw Error("sigma_S_m applies to non-PEC media (vacuum, linear, soft_magnetic)", n.path + "/sigma_S_m",
                "'conductor' and 'superconductor' are perfect conductors at RF; use kind 'linear' (mu_r 1) for a "
                "resistive metal whose eddy currents the full-wave solver should resolve.");
  if (m.kind == MaterialKind::Linear && n.has("B_sat")) {
    // a linear material's saturation flux density: used only as the saturation check of thin layers
    m.bh.B_sat = n.num("B_sat", 0.0);
    m.bh.model = "given";
    if (!(m.bh.B_sat > 0)) throw Error("B_sat must be > 0 (T)", n.path + "/B_sat");
  }
  const bool object_bh = n.has("bh") && n.j.at("bh").is_object();
  if (object_bh && m.kind != MaterialKind::Iron)
    throw axmp::model::msg::magnetic_not_applicable(
        "an object 'bh' (a magnetic law) applies to kind \"soft_magnetic\" (or its older name \"iron\") only",
        n.path + "/bh", "Give the material kind \"soft_magnetic\", or remove 'bh'.");
  if (object_bh) {
    parse_magnetic_law(n, m);
    parse_small_signal(n.at("bh"), m.bh);
    m.density = n.num("density", 7874.0);
    m.warm = n.boolean("warm", true);
  } else if (m.kind == MaterialKind::Iron) {
    m.bh.model = n.str("bh", "knee");
    m.bh.mu_r = m.mu_r;
    m.bh.B_sat = n.num("B_sat", 2.0);
    if (m.bh.model == "table") {
      Node B = n.at("B"), H = n.at("H");
      if (!B.j.is_array() || !H.j.is_array() || B.j.size() != H.j.size() || B.j.size() < 3) {
        throw Error("a B-H table needs arrays B and H of equal length >= 3", n.path);
      }
      for (size_t i = 0; i < B.j.size(); ++i) {
        m.bh.B.push_back(B.at(i).num());
        m.bh.H.push_back(H.at(i).num());
      }
      for (size_t i = 1; i < m.bh.B.size(); ++i) {
        if (!(m.bh.B[i] > m.bh.B[i - 1]) || !(m.bh.H[i] > m.bh.H[i - 1])) {
          throw Error("B-H table must be strictly increasing in both B and H", n.path,
                      "Start at (0, 0); the solver assumes a monotone (lossless, anhysteretic) curve.");
        }
      }
    } else if (m.bh.model != "knee") {
      throw Error("unknown B-H model '" + m.bh.model + "'", n.path + "/bh", "Use \"knee\" or \"table\".");
    }
    m.density = n.num("density", 7874.0);
    m.warm = n.boolean("warm", true);
  } else {
    m.density = n.num("density", 0.0);
    m.warm = n.boolean("warm", false);
  }
  m.cost_per_kg = n.num("cost_per_kg", 0.0);
  if (n.has("rf")) {
    Node f = n.at("rf");
    f.only({"model", "Rs_ohm", "f_ref", "exponent", "rho_ohm_m", "T_K", "magnetoresistance", "f_Hz", "notes", "RRR",
            "rho_300K_ohm_m", "rho_l_ohm_m2", "specularity", "v_F_m_s", "A_ohm_K", "Delta_over_kTc", "Tc_K",
            "R_res_ohm", "T_grid_K", "Rs_bcs_ohm", "flux_flow", "log_factor"});
    m.rf.model = f.str("model", f.has("rho_ohm_m") ? "skin" : (f.has("f_Hz") ? "table" : "power"));
    m.rf.owner = m.name;
    const std::string& model = m.rf.model;
    if (model != "skin" && model != "power" && model != "table" && model != "anomalous" && model != "bcs")
      throw Error("rf.model must be 'power', 'skin', 'table', 'anomalous' or 'bcs'", f.path + "/model",
                  "See docs/design_format.md (rf surface-resistance models).");
    // fields that belong to one model only: reject them elsewhere (a silently ignored parameter is worse than an error)
    const std::map<std::string, std::set<std::string>> owners = {
        {"Rs_ohm", {"power", "table"}}, {"exponent", {"power"}}, {"f_ref", {"power", "bcs"}},
        {"rho_ohm_m", {"skin", "anomalous"}}, {"f_Hz", {"table", "bcs"}}, {"RRR", {"anomalous"}},
        {"rho_300K_ohm_m", {"anomalous"}}, {"rho_l_ohm_m2", {"anomalous"}}, {"specularity", {"anomalous"}},
        {"v_F_m_s", {"anomalous"}}, {"A_ohm_K", {"bcs"}}, {"Delta_over_kTc", {"bcs"}}, {"Tc_K", {"bcs"}},
        {"R_res_ohm", {"bcs"}}, {"T_grid_K", {"bcs"}}, {"Rs_bcs_ohm", {"bcs"}}, {"log_factor", {"bcs"}},
        {"flux_flow", {"bcs", "power", "table"}}};
    for (auto& [key, ok] : owners)
      if (f.has(key) && !ok.count(model)) {
        std::string list;
        for (auto& o : ok) list += (list.empty() ? "'" : ", '") + o + "'";
        throw Error("rf field '" + key + "' does not belong to the '" + model + "' model", f.path + "/" + key,
                    "It is used by the model(s) " + list + "; remove it or change \"model\".");
      }
    if (model != "table" && f.has("Rs_ohm") && f.at("Rs_ohm").j.is_array())
      throw Error("Rs_ohm is a list: did you mean \"model\": \"table\" with f_Hz?", f.path + "/Rs_ohm");
    m.rf.Rs_ohm = model == "power" ? f.num("Rs_ohm", 0.0) : 0.0;
    m.rf.f_ref = f.num("f_ref", 1e6);
    m.rf.exponent = f.num("exponent", 0.0);
    m.rf.rho_ohm_m = f.num("rho_ohm_m", 0.0);
    m.rf.T_K = f.req_num("T_K");
    if (!(m.rf.T_K > 0)) throw Error("rf T_K must be > 0", f.path + "/T_K");
    if (model == "skin" && !(m.rf.rho_ohm_m > 0)) throw Error("skin model needs rho_ohm_m > 0", f.path);
    if (model == "power" && !(m.rf.Rs_ohm > 0)) throw Error("power model needs Rs_ohm > 0", f.path);
    // log-log (f, R_s) table from the arrays f_Hz and `rkey`
    auto read_f_table = [&]() {
      if (!f.has("f_Hz") || !f.at("f_Hz").j.is_array() || f.at("f_Hz").j.size() < 2)
        throw Error(strcat("the ", model, " model's table needs an array f_Hz of length >= 2"), f.path,
                    "Example: \"rf\": {\"model\": \"table\", \"f_Hz\": [1e9, 1e10], \"Rs_ohm\": [2e-3, 8e-3], \"T_K\": 4}");
      Node F = f.at("f_Hz");
      for (size_t i = 0; i < F.j.size(); ++i) {
        m.rf.tab_f_Hz.push_back(F.at(i).num());
        if (!(m.rf.tab_f_Hz[i] > 0) || (i > 0 && !(m.rf.tab_f_Hz[i] > m.rf.tab_f_Hz[i - 1])))
          throw Error("table f_Hz must be positive and strictly increasing", F.at(i).path);
      }
    };
    if (model == "table") {
      if (!f.has("f_Hz") || !f.has("Rs_ohm") || !f.at("f_Hz").j.is_array() || !f.at("Rs_ohm").j.is_array() ||
          f.at("f_Hz").j.size() != f.at("Rs_ohm").j.size() || f.at("f_Hz").j.size() < 2)
        throw Error("table model needs arrays f_Hz and Rs_ohm of equal length >= 2", f.path,
                    "Example: \"rf\": {\"model\": \"table\", \"f_Hz\": [1e9, 1e10], \"Rs_ohm\": [2e-3, 8e-3], \"T_K\": 4}");
      read_f_table();
      Node Rv = f.at("Rs_ohm");
      for (size_t i = 0; i < Rv.j.size(); ++i) {
        m.rf.tab_Rs_ohm.push_back(Rv.at(i).num());
        if (!(m.rf.tab_Rs_ohm[i] > 0)) throw Error("table Rs_ohm values must be positive", Rv.at(i).path);
      }
    }
    if (model == "anomalous") {
      // resistivity at T_K: rho_ohm_m, or rho_300K_ohm_m / RRR. RRR is the standard residual-resistivity ratio
      // rho(room temperature) / rho(4.2 K): it gives the residual resistivity, so it is only accepted for
      // T_K <= 20 K, where pure copper (and other pure metals) are at their residual value (say which room
      // temperature your RRR refers to; copper: rho(293 K) = 1.678e-8, rho(300 K) = 1.725e-8 ohm m, CRC)
      const bool by_rho = f.has("rho_ohm_m"), by_rrr = f.has("RRR") || f.has("rho_300K_ohm_m");
      if (by_rho == by_rrr)
        throw Error("anomalous model needs either rho_ohm_m (resistivity at T_K) or RRR together with rho_300K_ohm_m",
                    f.path, "Example (copper, RRR 100): \"rf\": {\"model\": \"anomalous\", \"RRR\": 100, "
                    "\"rho_300K_ohm_m\": 1.725e-8, \"rho_l_ohm_m2\": 6.6e-16, \"specularity\": 0, \"T_K\": 4}");
      if (by_rrr) {
        const double rrr = f.req_num("RRR"), r300 = f.req_num("rho_300K_ohm_m");
        if (!(rrr >= 1)) throw Error("RRR must be >= 1", f.path + "/RRR");
        if (!(r300 > 0)) throw Error("rho_300K_ohm_m must be > 0", f.path + "/rho_300K_ohm_m");
        if (m.rf.T_K > 20)
          throw Error(strcat("RRR gives the residual (low-temperature) resistivity rho_300K / RRR, valid below ~20 K; "
                             "at T_K = ", m.rf.T_K, " K the phonon part of rho is not negligible"),
                      f.path + "/RRR",
                      "Give rho_ohm_m at T_K instead (copper: ~2e-9 ohm m at 77 K, 1.725e-8 at 300 K for any RRR).");
        m.rf.rho_ohm_m = r300 / rrr;
      }
      if (!(m.rf.rho_ohm_m > 0)) throw Error("anomalous model needs rho_ohm_m > 0", f.path + "/rho_ohm_m");
      m.rf.rho_l = f.req_num("rho_l_ohm_m2");
      if (!(m.rf.rho_l > 0))
        throw Error("rho_l_ohm_m2 (resistivity x mean free path) must be > 0", f.path + "/rho_l_ohm_m2",
                    "Copper: 6.6e-16 ohm m^2 (free-electron m v_F / n e^2; see docs/physics/surface_resistance.md).");
      m.rf.specularity = f.num("specularity", 0.0);
      if (!(m.rf.specularity >= 0 && m.rf.specularity <= 1))
        throw Error("specularity must be in [0, 1] (0 diffuse, 1 specular)", f.path + "/specularity");
      m.rf.v_F = f.num("v_F_m_s", 0.0);
      if (!(m.rf.v_F >= 0)) throw Error("v_F_m_s must be >= 0 (0: quasi-static, omega tau -> 0)", f.path + "/v_F_m_s");
    }
    if (model == "bcs") {
      m.rf.R_res = f.req_num("R_res_ohm");
      if (!(m.rf.R_res >= 0)) throw Error("R_res_ohm must be >= 0", f.path + "/R_res_ohm");
      m.rf.bcs_table = f.has("Rs_bcs_ohm") || f.has("T_grid_K") || f.has("f_Hz");
      if (m.rf.bcs_table) {
        for (const char* k : {"A_ohm_K", "Delta_over_kTc", "Tc_K", "f_ref", "log_factor"})
          if (f.has(k))
            throw Error(strcat("bcs: '", k, "' belongs to the analytic form, not to a tabulated R_BCS(f, T)"),
                        f.path + "/" + k, "Give either A_ohm_K, f_ref, Delta_over_kTc, Tc_K or f_Hz, T_grid_K, Rs_bcs_ohm.");
        if (!f.has("f_Hz") || !f.has("T_grid_K") || !f.has("Rs_bcs_ohm"))
          throw Error("a tabulated R_BCS needs f_Hz, T_grid_K and Rs_bcs_ohm (rows per T)", f.path,
                      "Example: \"T_grid_K\": [2, 4.2], \"f_Hz\": [1e9, 2e9], \"Rs_bcs_ohm\": [[5e-9, 2e-8], [3e-7, 1.2e-6]]");
        read_f_table();
        Node Tg = f.at("T_grid_K"), Rb = f.at("Rs_bcs_ohm");
        std::vector<double> Ts;
        if (!Tg.j.is_array() || Tg.j.empty()) throw Error("T_grid_K must be a non-empty list", Tg.path);
        for (size_t i = 0; i < Tg.j.size(); ++i) {
          Ts.push_back(Tg.at(i).num());
          if (!(Ts[i] > 0) || (i > 0 && !(Ts[i] > Ts[i - 1])))
            throw Error("T_grid_K must be positive and strictly increasing", Tg.at(i).path);
        }
        const size_t nf = m.rf.tab_f_Hz.size();
        if (Ts.empty() || !Rb.j.is_array() || Rb.j.size() != Ts.size())
          throw Error("bcs table: Rs_bcs_ohm must be a list of rows, one per T_grid_K entry, each with one value per f_Hz",
                      f.path + "/Rs_bcs_ohm", "Example: \"T_grid_K\": [2, 4.2], \"f_Hz\": [1e9, 2e9], "
                      "\"Rs_bcs_ohm\": [[5e-9, 2e-8], [3e-7, 1.2e-6]]");
        std::vector<std::vector<double>> R(Ts.size());
        for (size_t i = 0; i < Ts.size(); ++i) {
          Node row = Rb.at(i);
          if (!row.j.is_array() || row.j.size() != nf)
            throw Error(strcat("bcs table row ", i, " must have ", nf, " values (one per f_Hz)"), row.path);
          for (size_t k = 0; k < nf; ++k) {
            R[i].push_back(row.at(k).num());
            if (!(R[i][k] > 0)) throw Error("Rs_bcs_ohm values must be positive", row.at(k).path);
          }
        }
        // reduce to the material temperature T_K: ln R linear in 1/T (Arrhenius), no extrapolation
        const double T = m.rf.T_K;
        if (!(T >= Ts.front() * (1 - 1e-12) && T <= Ts.back() * (1 + 1e-12)))
          throw Error(strcat("bcs table covers T = ", Ts.front(), " .. ", Ts.back(), " K, not T_K = ", T, " K (no extrapolation)"),
                      f.path + "/T_grid_K");
        size_t i = 0;
        while (i + 2 < Ts.size() && T > Ts[i + 1]) ++i;
        for (size_t k = 0; k < nf; ++k) {
          double r = R[i][k];
          if (Ts.size() > 1) {
            const double t = (1 / T - 1 / Ts[i]) / (1 / Ts[i + 1] - 1 / Ts[i]);
            r = std::exp(std::log(R[i][k]) + t * std::log(R[i + 1][k] / R[i][k]));
          }
          m.rf.tab_Rs_ohm.push_back(r);
        }
      } else {
        m.rf.bcs_A = f.req_num("A_ohm_K");
        m.rf.f_ref = f.req_num("f_ref");
        m.rf.bcs_gap = f.req_num("Delta_over_kTc");
        m.rf.bcs_Tc = f.req_num("Tc_K");
        if (!(m.rf.bcs_A > 0)) throw Error("A_ohm_K must be > 0", f.path + "/A_ohm_K",
                                             "Niobium (Padamsee-style fit): A_ohm_K = 2e-4 with f_ref = 1.5e9.");
        if (!(m.rf.f_ref > 0)) throw Error("f_ref must be > 0", f.path + "/f_ref");
        if (!(m.rf.bcs_gap > 0)) throw Error("Delta_over_kTc must be > 0", f.path + "/Delta_over_kTc");
        if (!(m.rf.bcs_Tc > 0)) throw Error("Tc_K must be > 0", f.path + "/Tc_K");
        m.rf.bcs_log = f.boolean("log_factor", false);
        if (m.rf.bcs_log && !(units::h * m.rf.f_ref < units::kB * m.rf.T_K))
          throw Error(strcat("bcs log_factor normalizes ln(2.246 kT/hf) at f_ref, which needs h f_ref < k T_K "
                             "(f_ref = ", m.rf.f_ref, " Hz, T_K = ", m.rf.T_K, " K)"),
                      f.path + "/log_factor", "Use a tabulated R_BCS(f, T) at this temperature.");
        if (!(m.rf.T_K < 0.5 * m.rf.bcs_Tc))
          throw Error(strcat("the analytic BCS form A/T (f/f_ref)^2 exp(-Delta/kT) holds for T < Tc/2; T_K = ", m.rf.T_K,
                             " K, Tc_K = ", m.rf.bcs_Tc, " K"),
                      f.path + "/T_K", "Use a tabulated R_BCS(f, T) (f_Hz, T_grid_K, Rs_bcs_ohm) from a full BCS code.");
      }
    }
    if (f.has("flux_flow")) {
      Node ff = f.at("flux_flow");
      if (ff.has("Rn_ohm"))
        throw Error("flux_flow: 'Rn_ohm' is not an input; give the physical inputs rho_n_ohm_m and lambda_m",
                    ff.path + "/Rn_ohm",
                    "The vortex term is the full local impedance Re sqrt(i mu0 w (i mu0 w lambda^2 + rho_v)), valid "
                    "also when the vortex resistivity is not small (docs/physics/surface_resistance.md Sec. 4).");
      ff.only({"B_T", "Bc2_T", "rho_n_ohm_m", "lambda_m", "f_depin_Hz", "creep_epsilon", "orientation", "notes"});
      m.rf.flux_flow = true;
      // B_T: a number, or "local" / absent: the local static field at the wall (cavity wall losses)
      m.rf.ff_B = std::numeric_limits<double>::quiet_NaN();
      if (ff.has("B_T") && !(ff.at("B_T").j.is_string() && ff.at("B_T").j.get<std::string>() == "local"))
        m.rf.ff_B = ff.req_num("B_T");
      m.rf.ff_Bc2 = ff.req_num("Bc2_T");
      m.rf.ff_rho_n = ff.req_num("rho_n_ohm_m");
      m.rf.ff_lambda = ff.req_num("lambda_m");
      m.rf.ff_f0 = ff.req_num("f_depin_Hz");
      m.rf.ff_eps = ff.num("creep_epsilon", 0.0);
      if (!(m.rf.ff_Bc2 > 0)) throw Error("flux_flow Bc2_T must be > 0", ff.path + "/Bc2_T");
      if (!std::isnan(m.rf.ff_B) && !(std::fabs(m.rf.ff_B) < m.rf.ff_Bc2))
        throw Error("flux_flow needs |B_T| < Bc2_T (mixed state); above B_c2 the material is normal", ff.path + "/B_T",
                    "Use a normal-metal model (skin, anomalous) for the wall instead.");
      if (!(m.rf.ff_rho_n > 0))
        throw Error("flux_flow rho_n_ohm_m (normal-state resistivity just above Tc) must be > 0", ff.path + "/rho_n_ohm_m",
                    "Typical: Nb3Sn ~1.5e-7, NbTi ~6e-7, Nb (RRR 300) ~5e-10 ohm m.");
      if (!(m.rf.ff_lambda > 0))
        throw Error("flux_flow lambda_m (London penetration depth) must be > 0", ff.path + "/lambda_m",
                    "Typical: Nb ~40e-9, Nb3Sn ~110e-9, NbTi ~300e-9 m.");
      if (!(m.rf.ff_f0 >= 0)) throw Error("flux_flow f_depin_Hz must be >= 0 (0: free flux flow)", ff.path + "/f_depin_Hz");
      if (!(m.rf.ff_eps >= 0 && m.rf.ff_eps <= 1))
        throw Error("flux_flow creep_epsilon must be in [0, 1] (0: no creep, 1: free flux flow)", ff.path + "/creep_epsilon");
      m.rf.ff_orientation = -1;
      if (ff.has("orientation")) {
        Node o = ff.at("orientation");
        if (o.j.is_string()) {
          if (o.j.get<std::string>() != "field")
            throw Error("flux_flow orientation must be \"field\" or a number in [0, 1]", o.path);
        } else {
          m.rf.ff_orientation = o.num();
          if (!(m.rf.ff_orientation >= 0 && m.rf.ff_orientation <= 1))
            throw Error("flux_flow orientation factor must be in [0, 1] (sin^2 of the angle between RF current and "
                        "vortices)", o.path);
        }
      }
    }
    if (f.has("magnetoresistance")) {
      if (model == "anomalous" || model == "bcs")
        throw Error("magnetoresistance is not combined with the '" + model + "' model", f.path + "/magnetoresistance",
                    model == "anomalous"
                        ? "At high field the cyclotron radius falls below the mean free path and the RS model no "
                          "longer applies (magnetoresistance changes the orbits, not the scattering time). Use a "
                          "measured R_s(f) at the operating field (\"table\"); \"anomalous\" with a zero-field rho "
                          "is then an uncontrolled estimate (docs/physics/surface_resistance.md Sec. 2.3)."
                        : "Vortex losses of a superconductor in a static field: use \"flux_flow\".");
      if (m.rf.flux_flow)
        throw Error("magnetoresistance and flux_flow cannot be combined", f.path + "/magnetoresistance");
      Node mr = f.at("magnetoresistance");
      mr.only({"model", "B0_T", "n", "B_T", "factor", "notes"});
      m.rf.mr_model = mr.str("model", mr.has("B_T") ? "table" : "kohler");
      if (m.rf.mr_model == "kohler") {
        m.rf.mr_B0 = mr.req_num("B0_T");
        m.rf.mr_n = mr.num("n", 2.0);
        if (!(m.rf.mr_B0 > 0)) throw Error("magnetoresistance B0_T must be > 0", mr.path + "/B0_T");
      } else if (m.rf.mr_model == "table") {
        Node B = mr.at("B_T"), F = mr.at("factor");
        if (!B.j.is_array() || !F.j.is_array() || B.j.size() != F.j.size() || B.j.size() < 2)
          throw Error("magnetoresistance table needs arrays B_T and factor of equal length >= 2", mr.path);
        for (size_t i = 0; i < B.j.size(); ++i) {
          m.rf.mr_B.push_back(B.at(i).num());
          m.rf.mr_factor.push_back(F.at(i).num());
          if (i > 0 && !(m.rf.mr_B[i] > m.rf.mr_B[i - 1]))
            throw Error("magnetoresistance B_T must be strictly increasing", B.path);
          if (!(m.rf.mr_factor[i] > 0)) throw Error("magnetoresistance factors must be positive", F.path);
        }
      } else {
        throw Error("magnetoresistance model must be 'kohler' or 'table'", mr.path + "/model");
      }
    }
  }
  // mechanics / thermal properties
  if (n.has("mechanical")) parse_mechanical(n.at("mechanical"), m.mech);
  if (n.has("thermal")) parse_thermal_material(n.at("thermal"), m.therm);
  return m;
}

Conductor parse_conductor(const std::string& name, const Node& n, const Conductor& base) {
  n.only({"law", "T_op", "fill_factor", "C0", "alpha", "beta", "gamma", "p", "q", "Bc20", "Tc0", "strain",
          "Ca1", "Ca2", "eps_0a", "Jc0", "B0", "b_exp", "k_anis", "T_ref", "Tc", "m_T", "B_T", "T_K", "Jc",
          "n_value", "E0", "tape_normal", "B_min", "notes"});
  // Defaults: overriding a built-in by name starts from it; otherwise the published parameter set of
  // the requested law supplies the defaults, so a design only gives what it changes.
  const std::string law = n.str("law", base.name.empty() ? std::string("nbti_bottura") : base.law);
  Conductor c;
  if (!base.name.empty() && base.law == law) {
    c = base;
  } else {
    bool found = false;
    for (auto& [bn, bc] : builtin_conductors()) {
      (void)bn;
      if (bc.law != law) continue;
      c = bc;
      found = true;
      break;
    }
    if (!found) c.law = law;
  }
  c.name = name;
  if (law != "nbti_bottura" && law != "nb3sn_durham" && law != "rebco_kim" && law != "table") {
    throw Error("unknown conductor law '" + law + "'", n.path + "/law",
                "Use nbti_bottura (NbTi, Bottura fit), nb3sn_durham (Nb3Sn, Durham/ITER scaling at fixed "
                "strain), rebco_kim (REBCO, anisotropic Kim) or table (Jc on a (B, T) grid).");
  }
  c.T_op = n.num("T_op", c.T_op);
  if (!(c.T_op > 0)) throw Error("T_op must be positive (K)", n.path + "/T_op");
  c.fill_factor = n.num("fill_factor", c.fill_factor);
  if (!(c.fill_factor > 0 && c.fill_factor <= 1))
    throw Error("fill_factor must be in (0, 1]", n.path + "/fill_factor",
                "It is the superconductor cross-section divided by the winding (or tape stack) cross-section, "
                "so the engineering current density is fill_factor times the superconductor's Jc.");
  c.C0 = n.num("C0", c.C0);
  c.alpha = n.num("alpha", c.alpha);
  c.beta = n.num("beta", c.beta);
  c.gamma = n.num("gamma", c.gamma);
  c.p = n.num("p", c.p);
  c.q = n.num("q", c.q);
  c.Bc20 = n.num("Bc20", c.Bc20);
  c.Tc0 = n.num("Tc0", c.Tc0);
  c.strain = n.num("strain", c.strain);
  c.Ca1 = n.num("Ca1", c.Ca1);
  c.Ca2 = n.num("Ca2", c.Ca2);
  c.eps_0a = n.num("eps_0a", c.eps_0a);
  c.Jc0 = n.num("Jc0", c.Jc0);
  c.B0 = n.num("B0", c.B0);
  c.b_exp = n.num("b_exp", c.b_exp);
  c.k_anis = n.num("k_anis", c.k_anis);
  c.T_ref = n.num("T_ref", c.T_ref);
  c.Tc = n.num("Tc", c.Tc);
  c.m_T = n.num("m_T", c.m_T);
  c.n_value = n.num("n_value", c.n_value);
  c.E0 = n.num("E0", c.E0);
  c.B_min = n.num("B_min", c.B_min);
  if (!(c.n_value > 1)) throw Error("n_value must be > 1 (E-J power-law exponent)", n.path + "/n_value");
  if (!(c.E0 > 0)) throw Error("E0 must be positive (V/m, the critical-current criterion)", n.path + "/E0");
  if (c.B_min < 0) throw Error("B_min must be >= 0 (T)", n.path + "/B_min");
  if (n.has("tape_normal")) {
    Vec2 v = n.at("tape_normal").vec2();
    const double L = std::hypot(v.r, v.z);
    if (!(L > 0)) throw Error("tape_normal must be a nonzero direction [n_r, n_z]", n.path + "/tape_normal");
    c.normal_r = v.r / L;
    c.normal_z = v.z / L;
  }
  if (law == "table") {
    Node B = n.at("B_T"), J = n.at("Jc");
    if (!B.j.is_array() || B.j.size() < 2) throw Error("a Jc table needs B_T with at least 2 values [T]", B.path);
    c.tab_B.clear();
    for (size_t i = 0; i < B.j.size(); ++i) {
      c.tab_B.push_back(B.at(i).num());
      if (i > 0 && !(c.tab_B[i] > c.tab_B[i - 1])) throw Error("B_T must be strictly increasing", B.path);
    }
    c.tab_T.clear();
    if (n.has("T_K")) {
      Node T = n.at("T_K");
      if (!T.j.is_array() || T.j.empty()) throw Error("T_K must be a non-empty array [K]", T.path);
      for (size_t i = 0; i < T.j.size(); ++i) {
        c.tab_T.push_back(T.at(i).num());
        if (i > 0 && !(c.tab_T[i] > c.tab_T[i - 1])) throw Error("T_K must be strictly increasing", T.path);
      }
    } else {
      c.tab_T.push_back(c.T_op);  // field-only table: valid at the operating temperature
    }
    const size_t nB = c.tab_B.size(), nT = c.tab_T.size();
    c.tab_Jc.clear();
    if (!J.j.is_array() || J.j.size() != nB * nT) {
      throw Error(strcat("Jc must list ", nB * nT, " values (len(B_T) * len(T_K), row-major with B outer)"), J.path,
                  "Without T_K the table is a function of the field alone, valid at T_op.");
    }
    for (size_t i = 0; i < J.j.size(); ++i) {
      c.tab_Jc.push_back(J.at(i).num());
      if (!(c.tab_Jc.back() >= 0)) throw Error("Jc values must be >= 0 (A/m^2)", J.path);
    }
    if (nT > 1 && c.tab_T.back() <= c.T_op)
      throw Error("the Jc table must reach above T_op for a temperature margin", n.path + "/T_K");
  } else if (n.has("B_T") || n.has("T_K") || n.has("Jc")) {
    throw Error("B_T / T_K / Jc belong to the 'table' law", n.path, "Set \"law\": \"table\".");
  }
  c.anisotropic = law == "rebco_kim" || (law == "table" && c.k_anis != 1.0);
  return c;
}

}  // namespace detail

using namespace detail;

std::optional<MaterialKind> material_kind_of(const std::string& name) {
  if (name == "vacuum") return MaterialKind::Vacuum;
  if (name == "linear") return MaterialKind::Linear;
  if (name == "soft_magnetic" || name == "iron") return MaterialKind::Iron;  // "iron": the kind's older name
  if (name == "superconductor") return MaterialKind::Superconductor;
  if (name == "conductor") return MaterialKind::Conductor;
  return std::nullopt;
}

const char* material_kind_name(MaterialKind k) {
  switch (k) {
    case MaterialKind::Vacuum: return "vacuum";
    case MaterialKind::Linear: return "linear";
    case MaterialKind::Iron: return "soft_magnetic";
    case MaterialKind::Superconductor: return "superconductor";
    case MaterialKind::Conductor: return "conductor";
  }
  return "vacuum";
}

std::string material_kind_label(const Material& m) {
  return m.kind_spelling.empty() ? std::string(material_kind_name(m.kind)) : m.kind_spelling;
}

double RFLoss::Rs_flux_flow(double f, double B, double s) const {
  if (!flux_flow) return 0.0;
  if (std::isnan(B)) B = ff_B;
  if (std::isnan(B))
    throw Error(strcat("rf flux_flow of material '", owner, "' takes |B| from the local static field, which only the "
                       "cavity wall-loss evaluation provides"),
                "/materials/" + owner + "/rf/flux_flow/B_T", "Give B_T explicitly for this analysis.");
  if (std::isnan(s)) s = ff_orientation >= 0 ? ff_orientation : 1.0;
  return axmp::rs::flux_flow(f, ff_rho_n, ff_lambda, B, ff_Bc2, ff_f0, ff_eps, s);
}

double RFLoss::Rs(double f) const { return Rs_base(f) + Rs_flux_flow(f); }

double RFLoss::Rs_base(double f) const {
  if (model == "skin") return axmp::rs::skin(f, rho_ohm_m);
  if (model == "anomalous") return axmp::rs::anomalous(f, rho_ohm_m, rho_l, specularity, v_F);
  if (model == "power") return Rs_ohm * std::pow(f / f_ref, exponent);
  if (model == "bcs" && !bcs_table) return axmp::rs::bcs(f, T_K, bcs_A, f_ref, bcs_gap, bcs_Tc, bcs_log) + R_res;
  if (model == "table" || model == "bcs") {
    const auto& F = tab_f_Hz;
    // relative tolerance at each end (an absolute one scaled by f_max could exceed f_min of a wide table)
    if (!(f >= F.front() * (1 - 1e-12) && f <= F.back() * (1 + 1e-12)))
      throw Error(strcat("rf ", model == "bcs" ? "R_BCS table" : "table", " of material '", owner, "' covers ",
                         F.front(), " to ", F.back(), " Hz, not f = ", f, " Hz (no extrapolation)"),
                  "/materials/" + owner + "/rf", "Extend the table to the frequencies of the analysis.");
    double r;
    if (f <= F.front()) {
      r = tab_Rs_ohm.front();
    } else if (f >= F.back()) {
      r = tab_Rs_ohm.back();
    } else {
      const size_t i = static_cast<size_t>(std::upper_bound(F.begin(), F.end(), f) - F.begin());
      const double t = std::log(f / F[i - 1]) / std::log(F[i] / F[i - 1]);
      r = std::exp(std::log(tab_Rs_ohm[i - 1]) + t * std::log(tab_Rs_ohm[i] / tab_Rs_ohm[i - 1]));
    }
    return r + (model == "bcs" ? R_res : 0.0);
  }
  return 0.0;
}

std::vector<std::pair<std::string, std::string>> RFLoss::warnings(double f) const {
  std::vector<std::pair<std::string, std::string>> w;
  const std::string who = "material '" + owner + "'";
  if (flux_flow)
    w.push_back({"flux_flow",
                 who + ": R_s includes a flux_flow (vortex) term: an order-of-magnitude model with large "
                       "uncertainty (pinning, creep, B_c2(T), lambda and rho_n of real walls; "
                       "docs/physics/surface_resistance.md Sec. 4)" +
                     std::string(ff_orientation >= 0
                                     ? strcat("; fixed orientation factor ", ff_orientation)
                                     : "; orientation factor sin^2(J, B0) per wall point where the engine computes it "
                                       "(cavity wall losses: axisymmetric, cross-section and 3D), else 1 (current perpendicular to the "
                                       "vortices: upper bound)")});
  if (model == "skin") {
    // classical skin in the anomalous regime: alpha with the copper rho*l (6.6e-16 ohm m^2; good metals 4e-16 .. 1e-15)
    const double a = axmp::rs::anomalous_alpha(f, rho_ohm_m, 6.6e-16);
    if (a > 1)
      w.push_back({"skin_anomalous",
                   strcat(who, ": classical skin model at f = ", f, " Hz with rho = ", rho_ohm_m,
                          " ohm m is in the anomalous-skin regime (alpha = ", a, " > 1 with the copper rho*l "
                          "6.6e-16 ohm m^2): it underestimates R_s (by ~4 % at alpha = 1, 13 % at 10, 40 % at 1e3, "
                          "diffuse) and overestimates Q. Use rf.model \"anomalous\" (e.g. the builtin 'copper'; "
                          "docs/physics/surface_resistance.md)")});
  }
  if (model == "bcs" && !bcs_table) {
    if (units::h * f > units::kB * T_K)
      w.push_back({"bcs_hf_kT", strcat(who, ": analytic BCS evaluated at h f > k T (f = ", f, " Hz, T_K = ", T_K,
                                       " K), outside its validity (hbar omega << k T); R_BCS there is indicative only")});
    else if (!bcs_log) {
      const double r = axmp::rs::bcs_log_ratio(f, f_ref, T_K);
      if (std::fabs(r - 1) > 0.1)
        w.push_back({"bcs_log",
                     strcat(who, ": analytic BCS scaled by f^2 from f_ref = ", f_ref, " Hz to ", f,
                            " Hz omits the Mattis-Bardeen factor ln(2.246 kT/hf), which changes R_BCS by x", r,
                            " here; set \"log_factor\": true or give a tabulated R_BCS(f, T)")});
    }
  }
  return w;
}

double RFLoss::mr(double B) const {
  B = std::fabs(B);
  if (mr_model == "kohler") return 1.0 + std::pow(B / mr_B0, mr_n);
  if (mr_model == "table" && !mr_B.empty()) {
    if (B <= mr_B.front()) return mr_factor.front();
    if (B >= mr_B.back()) return mr_factor.back();
    auto it = std::upper_bound(mr_B.begin(), mr_B.end(), B);
    const size_t i = static_cast<size_t>(it - mr_B.begin());
    const double t = (B - mr_B[i - 1]) / (mr_B[i] - mr_B[i - 1]);
    return mr_factor[i - 1] + t * (mr_factor[i] - mr_factor[i - 1]);
  }
  return 1.0;
}

double RFLoss::Rs_factor(double B) const {
  if (mr_model.empty()) return 1.0;
  return model == "skin" ? std::sqrt(mr(B)) : mr(B);
}

double RFLoss::Rs(double f, double B) const { return Rs(f) * Rs_factor(B); }

// ---------------------------------------------------------------- builtins
std::map<std::string, Material> builtin_materials() {
  std::map<std::string, Material> m;
  auto add = [&](const std::string& name, MaterialKind k) {
    Material x;
    x.name = name;
    x.kind = k;
    m[name] = x;
    return &m[name];
  };
  // ---- structural and thermal defaults (order-of-magnitude handbook values at the stated
  // temperature; see docs/physics/mechanics_thermal.md). Override them per design with the
  // "mechanical" / "thermal" material blocks before quoting engineering numbers.
  auto mech = [](Material* x, double E, double nu, double alpha, const char* notes) {
    x->mech.given = true;
    x->mech.E_Pa = E;
    x->mech.nu = nu;
    x->mech.alpha = alpha;
    x->mech.notes = notes;
  };
  auto therm = [](Material* x, double k, const char* notes) {
    x->therm.given = true;
    x->therm.k_const = k;
    x->therm.notes = notes;
  };
  add("vacuum", MaterialKind::Vacuum);
  add("air", MaterialKind::Vacuum);
  {
    // Stranded, epoxy-impregnated superconducting winding treated as an isotropic smeared solid:
    // roughly half metal (NbTi/Cu or Nb3Sn/Cu) and half epoxy + insulation by volume. Real windings
    // are strongly orthotropic (the hoop direction is stiff, the transverse directions are not), so
    // these numbers give the right order of magnitude only.
    auto* w = add("winding", MaterialKind::Vacuum);  // stranded winding: magnetically vacuum
    mech(w, 80.0e9, 0.30, 3.0e-3,
         "smeared isotropic impregnated coil, ~50 vol% metal + 50 vol% epoxy/insulation; real "
         "windings are orthotropic");
    therm(w, 1.0, "transverse (epoxy-dominated) conductivity of an impregnated coil near 4 K; "
                  "strongly anisotropic in reality");
  }
  {
    auto* sc = add("superconductor", MaterialKind::Superconductor);
    mech(sc, 105.0e9, 0.40, 1.43e-3, "niobium: E and nu near 4 K, alpha = integrated contraction 293 K -> 4 K");
    therm(sc, 5.0, "superconducting niobium near 4 K (electronic conduction suppressed; RRR dependent)");
  }
  {
    auto* nb = add("nb", MaterialKind::Superconductor);
    nb->density = 8570.0;
    mech(nb, 105.0e9, 0.40, 1.43e-3, "niobium: E and nu near 4 K, alpha = integrated contraction 293 K -> 4 K");
    therm(nb, 5.0, "superconducting niobium near 4 K (electronic conduction suppressed; RRR dependent)");
  }
  for (const char* name : {"copper", "copper_classical"}) {
    auto* cu = add(name, MaterialKind::Conductor);
    cu->density = 8960.0;
    // Cold copper, RRR ~ 100: residual resistivity rho = 1.7e-10 ohm m at T_K = 0.03 K.
    // `copper`: Reuter-Sondheimer anomalous skin effect, diffuse (p = 0), quasi-static, with the
    // copper rho*l = 6.6e-16 ohm m^2 (mean free path 3.9 um). It equals the classical value below ~100 kHz
    // (alpha << 1) and is 2.4 % above it at 1 MHz, 10 % at 10 MHz, 30 % at 100 MHz, 1.65x at 1 GHz.
    // `copper_classical`: the classical skin sqrt(pi f mu0 rho) with the same rho, for like-for-like comparisons
    // with classical impedance boundary conditions (COMSOL).
    // docs/physics/surface_resistance.md Sec. 1.1.
    cu->rf.owner = name;
    cu->rf.rho_ohm_m = 1.7e-10;
    cu->rf.T_K = 0.03;
    if (std::string(name) == "copper") {
      cu->rf.model = "anomalous";
      cu->rf.rho_l = 6.6e-16;
      cu->rf.specularity = 0.0;
      cu->rf.v_F = 0.0;
    } else {
      cu->rf.model = "skin";
    }
    mech(cu, 130.0e9, 0.34, 3.26e-3, "OFHC copper near 4 K; alpha = integrated contraction 293 K -> 4 K");
    therm(cu, 600.0, "OFHC copper, RRR ~ 100, near 4 K");
  }
  auto* fe = add("iron", MaterialKind::Iron);
  fe->kind_spelling = "iron";  // the resolved design shows the built-in iron materials' kind by its older name
  fe->mu_r = 1000.0;
  fe->bh.model = "knee";
  fe->bh.mu_r = 1000.0;
  fe->bh.B_sat = 2.0;
  fe->density = 7874.0;
  fe->warm = true;
  mech(fe, 211.0e9, 0.29, 1.98e-3,
       "soft iron at room temperature; alpha (contraction 293 K -> 4 K) is only applied when the material is "
       "declared cold (warm: false)");
  therm(fe, 80.0, "pure iron at room temperature (~30 W/(m K) near 4 K)");
  m["iron_knee"] = *fe;
  m["iron_knee"].name = "iron_knee";
  // ---- end structural and thermal defaults ----
  return m;
}

std::map<std::string, Conductor> builtin_conductors() {
  std::map<std::string, Conductor> m;
  {
    // NbTi, Bottura's practical fit with the LHC strand parameters (IEEE TAS 10 (2000) 1054):
    // C0 = 90.3 kA T/mm^2, Bc20 = 14.5 T, Tc0 = 9.2 K, alpha = 0.57, beta = 0.90, gamma = 2.32.
    Conductor c;
    c.name = "nbti";
    c.law = "nbti_bottura";
    c.C0 = 90.3e3 * 1e6;  // kA T/mm^2 -> A T/m^2
    c.alpha = 0.57;
    c.beta = 0.90;
    c.gamma = 2.32;
    c.Bc20 = 14.5;
    c.Tc0 = 9.2;
    c.T_op = 4.2;
    c.B_min = 0.05;  // the fit diverges as B^-0.43 at low field
    c.n_value = 40;
    m["nbti"] = c;
  }
  {
    // Nb3Sn, Durham/ITER unified scaling law with the EU-DEMO/ITER-type strand parameters
    // (C = 83075 A T/mm^2, Bc20 = 33.24 T, Tc0 = 16.34 K, p = 0.593, q = 2.156, Ca1 = 50.06,
    // Ca2 = 0, eps_0a = 3.12e-3); `strain` is the total axial strain (applied + pre-compression).
    Conductor c;
    c.name = "nb3sn";
    c.law = "nb3sn_durham";
    c.C0 = 83075.0 * 1e6;  // A T/mm^2 -> A T/m^2
    c.p = 0.593;
    c.q = 2.156;
    c.Bc20 = 33.24;
    c.Tc0 = 16.34;
    c.Ca1 = 50.06;
    c.Ca2 = 0.0;
    c.eps_0a = 3.12e-3;
    c.strain = 0.0;
    c.T_op = 4.2;
    c.B_min = 0.05;
    c.n_value = 30;
    m["nb3sn"] = c;
  }
  {
    // REBCO coated conductor, anisotropic Kim fit of Grilli et al., IEEE TAS 24 (2014) 8000508,
    // Table II set #1 (77 K): Jc0 = 4.75e10 A/m^2, B0 = 35 mT, b_exp = 0.6, k = 0.25.  The
    // reduced-temperature factor is a convenience extension (see docs/validation/hts.md).
    Conductor c;
    c.name = "rebco";
    c.law = "rebco_kim";
    c.Jc0 = 4.75e10;
    c.B0 = 0.035;
    c.b_exp = 0.6;
    c.k_anis = 0.25;
    c.T_ref = 77.0;
    c.Tc = 92.0;
    c.m_T = 1.5;
    c.T_op = 77.0;
    c.n_value = 25;
    c.normal_r = 0.0;
    c.normal_z = 1.0;  // pancake winding: the harmful field component is the axial one
    c.anisotropic = true;
    m["rebco"] = c;
  }
  return m;
}

Benchmark builtin_benchmark(const std::string& name) {
  // Built-in readout benchmark sets {name, Q, T [K], eta_A}: one optimistic and two conservative choices.
  if (name == "optimistic") return {"optimistic", 2e7, 0.010, 0.1};
  if (name == "conservative") return {"conservative", 1e6, 0.030, 10.0};
  if (name == "conservative_solenoid") return {"conservative_solenoid", 1e5, 0.030, 10.0};
  throw Error("unknown benchmark '" + name + "'", "/benchmarks",
              "Built-in benchmarks: optimistic, conservative, conservative_solenoid; or give {name, Q, T, eta_A}.");
}

// ---------------------------------------------------------------- Shape/Path
json Shape::resolved() const {
  switch (kind) {
    case Kind::Rect:
      return {{"rect", {{"r", {r0, r1}}, {"z", {z0, z1}}, {"fillet", fillet}}}};
    case Kind::Frame:
      return {{"frame", {{"r", {r0, r1}}, {"z", {z0, z1}}, {"fillet", fillet}, {"thickness", thickness}}}};
    case Kind::Polygon: {
      json pts = json::array();
      for (auto& p : points) pts.push_back({p.r, p.z});
      json b = {{"points", pts}, {"fillet", fillet}};
      if (!fillets.empty()) b["fillets"] = fillets;
      return {{"polygon", b}};
    }
    case Kind::Disk:
      return {{"disk", {{"center", {center.r, center.z}}, {"radius", radius}}}};
    case Kind::Contour: {
      json sg = json::array();
      for (auto& c : segments) {
        if (c.ellipse)
          sg.push_back({{"ellipse", {{"center", {c.center.r, c.center.z}}, {"axes", {c.ar, c.az}}, {"t", {c.t0, c.t1}}}}});
        else
          sg.push_back({{"line", {c.to.r, c.to.z}}});
      }
      return {{"contour", {{"start", {start.r, start.z}}, {"segments", sg}}}};
    }
    case Kind::Imported:
      return {{"imported", imported}};
    case Kind::Union:
    case Kind::Difference: {
      json a = json::array();
      for (auto& c : children) a.push_back(c.resolved());
      return {{kind == Kind::Union ? "union" : "difference", a}};
    }
  }
  return {};
}

void Shape::bbox(double& rmin, double& rmax, double& zmin, double& zmax) const {
  rmin = zmin = 1e300;
  rmax = zmax = -1e300;
  auto grow = [&](double r, double z) {
    rmin = std::min(rmin, r); rmax = std::max(rmax, r);
    zmin = std::min(zmin, z); zmax = std::max(zmax, z);
  };
  switch (kind) {
    case Kind::Rect:
    case Kind::Frame: grow(r0, z0); grow(r1, z1); break;
    case Kind::Polygon: for (auto& p : points) grow(p.r, p.z); break;
    case Kind::Contour:
      grow(start.r, start.z);
      for (auto& c : segments) {
        grow(c.to.r, c.to.z);
        if (c.ellipse)
          for (int m = 1; m < 256; ++m) {
            const double t = c.t0 + (c.t1 - c.t0) * m / 256.0;
            grow(c.center.r + c.ar * std::cos(t), c.center.z + c.az * std::sin(t));
          }
      }
      break;
    case Kind::Disk: grow(center.r - radius, center.z - radius); grow(center.r + radius, center.z + radius); break;
    case Kind::Union:
      for (auto& c : children) {
        double a, b, d, e;
        c.bbox(a, b, d, e);
        grow(a, d); grow(b, e);
      }
      break;
    case Kind::Difference: children.front().bbox(rmin, rmax, zmin, zmax); break;
    case Kind::Imported: break;  // extent known only from mesh.file
  }
}

json Path::resolved() const {
  auto pts = [&]() {
    json a = json::array();
    for (auto& p : points) a.push_back({p.r, p.z});
    return a;
  };
  switch (kind) {
    case Kind::Segment: return {{"segment", pts()}};
    case Kind::Polyline: return {{"polyline", {{"points", pts()}, {"closed", closed}}}};
    case Kind::Rect: return {{"rect", {{"r", {r0, r1}}, {"z", {z0, z1}}, {"fillet", fillet}}}};
    case Kind::Arc:
      return {{"arc", {{"center", {center.r, center.z}}, {"radius", radius}, {"angles", {angle0, angle1}}}}};
  }
  return {};
}

void Path::bbox(double& rmin, double& rmax, double& zmin, double& zmax) const {
  rmin = zmin = 1e300;
  rmax = zmax = -1e300;
  auto grow = [&](double r, double z) {
    rmin = std::min(rmin, r); rmax = std::max(rmax, r);
    zmin = std::min(zmin, z); zmax = std::max(zmax, z);
  };
  if (kind == Kind::Rect) {
    grow(r0, z0); grow(r1, z1);
  } else if (kind == Kind::Arc) {
    grow(center.r - radius, center.z - radius); grow(center.r + radius, center.z + radius);
  } else {
    for (auto& p : points) grow(p.r, p.z);
  }
}

json Solid::resolved() const {
  auto v3 = [](const Vec3& v) { return json::array({v.x, v.y, v.z}); };
  json out;
  switch (kind) {
    case Kind::Box: out = {{"box", {{"min", v3(p0)}, {"max", v3(p1)}}}}; break;
    case Kind::Cylinder: out = {{"cylinder", {{"base", v3(p0)}, {"axis", v3(p1)}, {"radius", r1}}}}; break;
    case Kind::Cone: out = {{"cone", {{"base", v3(p0)}, {"axis", v3(p1)}, {"r1", r1}, {"r2", r2}}}}; break;
    case Kind::Sphere: out = {{"sphere", {{"center", v3(center)}, {"radius", r1}}}}; break;
    case Kind::Torus: out = {{"torus", {{"center", v3(center)}, {"axis", v3(axis)}, {"major", r1}, {"minor", r2}}}}; break;
    case Kind::Revolve:
      out = {{"revolve", {{"profile", profile.resolved()}, {"center", v3(center)}, {"axis", v3(axis)},
                          {"angles", {angle0, angle1}}}}};
      break;
    case Kind::Extrude: {
      json pts = json::array();
      for (auto& q : polygon) pts.push_back({q.r, q.z});
      out = {{"extrude", {{"polygon", pts}, {"z", {z0, z1}}}}};
      break;
    }
    case Kind::Step: out = {{"step", {{"file", file}, {"scale", scale}}}}; break;
    case Kind::WedgeFrame: out = {{"wedge_frame", wedge}}; break;
    case Kind::Imported: out = {{"imported", imported}}; break;
    case Kind::Union:
    case Kind::Difference:
    case Kind::Intersection: {
      json a = json::array();
      for (auto& c : children) a.push_back(c.resolved());
      out = {{kind == Kind::Union ? "union" : kind == Kind::Difference ? "difference" : "intersection", a}};
      break;
    }
  }
  if (has_rotation) out["rotate"] = {{"axis", v3(rot_axis)}, {"angle_deg", rot_deg}, {"origin", v3(rot_origin)}};
  if (translate.x != 0 || translate.y != 0 || translate.z != 0) out["translate"] = v3(translate);
  return out;
}

// ---------------------------------------------------------------- Design
const Material& Design::material_of_region(const std::string& region) const {
  for (auto& r : regions) {
    if (r.name == region) return materials.at(r.material);
  }
  for (auto& c : curves) {
    if (c.name == region) return materials.at(c.material);
  }
  throw Error("no region or curve named '" + region + "'");
}

const Region* Design::find_region(const std::string& name) const {
  for (auto& r : regions) if (r.name == name) return &r;
  return nullptr;
}

const Curve* Design::find_curve(const std::string& name) const {
  for (auto& c : curves) if (c.name == name) return &c;
  return nullptr;
}

// fullwave.adaptive (3D): the band, tolerance and budget of an adaptive sweep. `fw` is the fullwave node; the initial
// points become f.frequencies, so everything that reads the sweep's frequencies (mesh sizing, the exterior map's
// multipole order) sees the band.
static void parse_adaptive_sweep(const Node& fw, FullWaveSpec& f, bool is3d) {
  const Node n = fw.at("adaptive");
  n.only({"f_min_Hz", "f_max_Hz", "tolerance", "max_solves", "initial_points", "spacing", "dense_points", "notes"});
  if (!is3d)
    throw Error("fullwave.adaptive is implemented for 3D full-wave sweeps only", n.path,
                "Give the axisymmetric sweep's frequencies as fullwave.frequencies or f_min/f_max/points.");
  if (fw.has("frequencies") || fw.has("f_min") || fw.has("f_max") || fw.has("points"))
    throw Error("give either fullwave.adaptive or 'frequencies'/'f_min'/'f_max'/'points', not both", n.path,
                "The adaptive sweep chooses its own frequencies in [f_min_Hz, f_max_Hz].");
  auto& a = f.adaptive;
  a.enabled = true;
  a.f_min_Hz = n.req_num("f_min_Hz");
  a.f_max_Hz = n.req_num("f_max_Hz");
  if (!(std::isfinite(a.f_min_Hz) && std::isfinite(a.f_max_Hz) && a.f_min_Hz > 0 && a.f_max_Hz > a.f_min_Hz))
    throw Error("fullwave.adaptive needs 0 < f_min_Hz < f_max_Hz (Hz)", n.path);
  // the band must hold distinct frequencies at the candidate grid's resolution
  if (!(a.f_max_Hz - a.f_min_Hz > 1e-9 * a.f_max_Hz))
    throw Error("fullwave.adaptive band is narrower than 1e-9 of f_max_Hz", n.path,
                "Widen the band, or list the frequencies in fullwave.frequencies.");
  a.tolerance = n.num("tolerance", a.tolerance);
  if (!(a.tolerance >= 1e-6 && a.tolerance <= 0.1))
    throw Error("fullwave.adaptive.tolerance must lie in [1e-6, 0.1] (relative)", n.path + "/tolerance",
                "Below 1e-6 the fit tolerance (1e-3 x the tolerance) reaches the solves' own accuracy (true residual "
                "about 1e-10, gated at 1e-6) and the fit would chase noise; 1e-3 is the default.");
  const double ip = n.num("initial_points", a.initial_points);
  if (!(ip >= 3 && ip <= 50 && std::floor(ip) == ip))
    throw Error("fullwave.adaptive.initial_points must be an integer between 3 and 50 (the band ends included)",
                n.path + "/initial_points");
  a.initial_points = static_cast<int>(ip);
  const double ms = n.num("max_solves", std::max<double>(a.max_solves, ip));
  if (!(ms >= ip && ms <= 500 && std::floor(ms) == ms))
    throw Error("fullwave.adaptive.max_solves must be an integer between initial_points and 500",
                n.path + "/max_solves");
  a.max_solves = static_cast<int>(ms);
  a.spacing = n.str("spacing", a.spacing);
  if (a.spacing != "log" && a.spacing != "linear")
    throw Error("fullwave.adaptive.spacing must be \"log\" or \"linear\"", n.path + "/spacing");
  const double dp = n.num("dense_points", a.dense_points);
  if (!(dp >= 2 && dp <= 20000 && std::floor(dp) == dp))
    throw Error("fullwave.adaptive.dense_points must be an integer between 2 and 20000", n.path + "/dense_points");
  a.dense_points = static_cast<int>(dp);
  // the initial points: the band ends exactly, the rest log- or linearly spaced
  const int np = a.initial_points;
  for (int i = 0; i < np; ++i) {
    const double t = double(i) / (np - 1);
    double x = a.spacing == "log" ? a.f_min_Hz * std::pow(a.f_max_Hz / a.f_min_Hz, t)
                                  : a.f_min_Hz + t * (a.f_max_Hz - a.f_min_Hz);
    if (i == 0) x = a.f_min_Hz;
    if (i == np - 1) x = a.f_max_Hz;
    f.frequencies.push_back(x);
  }
}

// ---- 3D cavity haloscopes (beta; kept apart from the 2D cavity block)
static void parse_eigensolver_3d(const Node& n, FullWaveSpec& f, bool is3d) {
  n.only({"method", "max_iter", "tol", "max_steps", "completeness_steps", "notes"});
  if (!is3d)
    throw Error("fullwave.eigensolver selects the 3D eigensolver; axisymmetric designs always use shift-invert "
                "Lanczos", n.path, "Remove fullwave.eigensolver (use fullwave.target_f_Hz to target modes in 2D).");
  auto& e = f.eigensolver;
  e.method = n.str("method", "");
  if (!e.method.empty() && e.method != "ame" && e.method != "shift_invert")
    throw Error("fullwave.eigensolver.method must be \"ame\" or \"shift_invert\"", n.path + "/method");
  const double it = n.num("max_iter", 500.0), tol = n.num("tol", 1e-8), ms = n.num("max_steps", 0.0);
  if (!(it >= 1 && it <= 100000 && std::floor(it) == it))
    throw Error("max_iter must be an integer between 1 and 100000", n.path + "/max_iter");
  if (!(tol > 0 && tol < 1)) throw Error("tol must lie in (0, 1)", n.path + "/tol");
  if (!(ms >= 0 && ms <= 5000 && std::floor(ms) == ms))
    throw Error("max_steps must be an integer between 0 (automatic) and 5000", n.path + "/max_steps");
  e.max_iter = static_cast<int>(it);
  e.tol = tol;
  e.max_steps = static_cast<int>(ms);
  const double cs = n.num("completeness_steps", 20.0);
  if (!(cs >= 0 && cs <= 500 && std::floor(cs) == cs))
    throw Error("completeness_steps must be an integer between 0 (no check) and 500", n.path + "/completeness_steps");
  e.completeness_steps = static_cast<int>(cs);
  if (e.method == "ame" && f.target_f_Hz > 0)
    throw Error("AME returns the lowest modes and cannot target a frequency", n.path + "/method",
                "Use \"method\": \"shift_invert\" (the default with target_f_Hz) or remove target_f_Hz.");
  if (e.method == "shift_invert" && !(f.target_f_Hz > 0))
    throw Error("shift_invert needs fullwave.target_f_Hz (the shift)", n.path + "/method",
                "Give target_f_Hz; for the lowest modes use \"ame\".");
}

static void parse_cavity_3d(const Node& n, Design& d) {
  n.only({"interior_point", "form_factor", "losses", "wall_material", "allow_lossless_walls", "mode_overlaps",
          "wall_samples", "notes"});
  auto& c = d.cavity3d;
  c.enabled = true;
  if (!d.fullwave.enabled || d.fullwave.modes == 0)
    throw Error("the cavity analysis post-processes eigenmodes: it needs fullwave.modes > 0", n.path,
                "Add \"fullwave\": {\"modes\": 6, \"boundary\": \"pec\", \"rf_only\": true}.");
  if (!d.fullwave.frequencies.empty())
    throw Error("a cavity design cannot have a full-wave frequency sweep yet", "/fullwave/frequencies",
                "Remove the frequencies, or run the sweep in a separate design without the cavity section.");
  if (!d.fullwave.rf_only)
    throw Error("a 3D cavity design needs fullwave.rf_only (closed PEC domain, no static solve)", n.path,
                "Set \"fullwave\": {\"rf_only\": true, \"boundary\": \"pec\", ...}; the static field B0 for the form "
                "factor is fullwave.source (uniform or filament segments: the applied field, not a Meissner-screened one).");
  if (!n.has("interior_point"))
    throw Error("missing required field 'interior_point' (a point [x, y, z] inside the cavity)", n.path);
  c.interior_point = vec3(n.at("interior_point"));
  if (n.has("form_factor")) {
    Node ff = n.at("form_factor");
    ff.only({"B_ref_point", "notes"});
    if (ff.has("B_ref_point")) c.B_ref_point = vec3(ff.at("B_ref_point"));
  }
  c.losses = n.boolean("losses", true);
  c.mode_overlaps = n.boolean("mode_overlaps", false);
  c.wall_samples = n.boolean("wall_samples", false);
  if (c.wall_samples && !c.losses)
    throw Error("cavity.wall_samples needs cavity.losses (the wall quadrature)", n.path + "/wall_samples");
  c.wall_material = n.str("wall_material", "");
  c.allow_lossless_walls = n.boolean("allow_lossless_walls", false);
  if (!c.wall_material.empty()) {
    auto it = d.materials.find(c.wall_material);
    if (it == d.materials.end())
      throw Error("cavity.wall_material '" + c.wall_material + "' is not a material", n.path + "/wall_material",
                  "Define it under \"materials\" (a conductor with an \"rf\" block).");
    if (c.losses && it->second.rf.model.empty() && !c.allow_lossless_walls)
      throw Error("cavity.wall_material '" + c.wall_material + "' has no rf data: the wall would be lossless and "
                  "Q0 would leave out the wall loss", n.path + "/wall_material",
                  "Give the material an \"rf\" block (e.g. {\"model\": \"skin\", \"rho_ohm_m\": 1.7e-8, \"T_K\": 4}), "
                  "or set \"cavity\": {\"allow_lossless_walls\": true} if lossless walls are intended.");
  }
}

// ---- the background field (docs/design_format.md, "Background field") ----
namespace {

const char* const kBackgroundKinds = "'uniform', 'grid', 'loop', 'dipole', 'grid_A' or 'sum'";
constexpr size_t kGridABytesLimit = size_t(1) << 28;  // 256 MiB per rank

// a vector of three numbers at n (a direction is checked non-zero by the caller)
void bg_vec3(const Node& n, double v[3]) {
  if (!n.j.is_array() || n.j.size() != 3) throw Error("expected a vector of three numbers [x, y, z]", n.path);
  for (size_t i = 0; i < 3; ++i) v[i] = n.at(i).num();
}
void bg_nonzero(const double v[3], const std::string& path, const char* what) {
  if (!(v[0] != 0 || v[1] != 0 || v[2] != 0) || !std::isfinite(v[0] + v[1] + v[2]))
    throw Error(strcat(what, " must be a non-zero finite vector"), path);
}
// an array of numbers; plain JSON numbers are read directly (a grid_A carries millions of them)
std::vector<double> bg_numbers(const Node& n) {
  if (!n.j.is_array()) throw Error("expected an array of numbers", n.path);
  std::vector<double> v;
  v.reserve(n.j.size());
  for (size_t i = 0; i < n.j.size(); ++i) {
    const json& e = n.j[i];
    v.push_back(e.is_number() ? e.get<double>() : n.at(i).num());
  }
  return v;
}

// Canonical spellings of the default path (the same potential as the legacy uniform field or grid about the z axis
// through the origin): reduced to the legacy keys so that they run the legacy code.
void canonicalize_background(Background& b) {
  if (b.type == "uniform") {
    if (b.has_B && b.B[0] == 0.0 && b.B[1] == 0.0) {
      b.Bz = b.B[2];
      b.has_B = false;
      b.B[2] = 0.0;
    }
    if (!b.has_B && b.has_axis && b.axis[0] == 0.0 && b.axis[1] == 0.0 && b.axis[2] > 0) {
      b.has_axis = false;
      b.axis[2] = 1.0;
    }
    // B x (x - p)/2 does not depend on the component of p along B: a centre on the z axis is the origin's potential
    if (!b.has_B && !b.has_axis && b.has_center && b.center[0] == 0.0 && b.center[1] == 0.0) {
      b.has_center = false;
      b.center[2] = 0.0;
    }
  } else if (b.type == "grid") {
    if (b.has_axis && b.axis[0] == 0.0 && b.axis[1] == 0.0 && b.axis[2] > 0) {
      b.has_axis = false;
      b.axis[2] = 1.0;
    }
    if (b.has_center && b.center[0] == 0.0 && b.center[1] == 0.0 && b.center[2] == 0.0) b.has_center = false;
  }
}

// The node checks, the arrays' lengths and the size limit of a grid_A, in this order, from the node vectors and the
// lengths of the three potential arrays (before any of them is converted). `where` is the block's (or file's) path.
void check_grid_A_shape(const Background& b, const size_t len[3], const std::string& where) {
  const char* axes[3] = {"x", "y", "z"};
  const std::vector<double>* nodes[3] = {&b.x, &b.y, &b.z};
  for (int d = 0; d < 3; ++d) {
    const std::vector<double>& v = *nodes[d];
    if (v.size() < 2)
      throw Error(strcat("grid_A needs at least 2 nodes along ", axes[d], " (got ", v.size(), ")"),
                  strcat(where, "/", axes[d]));
    for (size_t i = 1; i < v.size(); ++i)
      if (!(v[i] > v[i - 1]))
        throw Error(strcat("the grid_A nodes along ", axes[d], " must increase strictly (node ", i, ")"),
                    strcat(where, "/", axes[d]));
  }
  const size_t nn = b.x.size() * b.y.size() * b.z.size();
  const char* comps[3] = {"Ax", "Ay", "Az"};
  for (int c = 0; c < 3; ++c)
    if (len[c] != nn)
      throw Error(strcat("grid_A ", comps[c], " has ", len[c], " values; nx ny nz = ", b.x.size(), " x ", b.y.size(),
                         " x ", b.z.size(), " = ", nn, " are needed (index (iz ny + iy) nx + ix)"),
                  strcat(where, "/", comps[c]));
  const size_t bytes = 24 * nn;
  if (bytes > kGridABytesLimit)
    throw Error(strcat("the grid_A background needs ", bytes, " bytes per MPI rank (24 per node, ", nn,
                       " nodes), above the limit of ", kGridABytesLimit, " bytes"),
                where, "Coarsen the grid or restrict its box to the region the design needs.",
                model::codes::background_grid_too_large,
                json{{"bytes_needed", bytes}, {"bytes_limit", kGridABytesLimit}, {"nodes", nn}}.dump());
}

// Inline arrays: the shape and the size are checked from the arrays' lengths before the potential is converted.
void read_grid_A_arrays(const Node& n, Background& b) {
  b.x = bg_numbers(n.at("x"));
  b.y = bg_numbers(n.at("y"));
  b.z = bg_numbers(n.at("z"));
  const char* comps[3] = {"Ax", "Ay", "Az"};
  size_t len[3];
  for (int c = 0; c < 3; ++c) {
    const Node a = n.at(comps[c]);
    if (!a.j.is_array()) throw Error("expected an array of numbers", a.path);
    len[c] = a.j.size();
  }
  check_grid_A_shape(b, len, n.path);
  std::shared_ptr<const std::vector<double>>* out[3] = {&b.Ax, &b.Ay, &b.Az};
  for (int c = 0; c < 3; ++c) *out[c] = std::make_shared<std::vector<double>>(bg_numbers(n.at(comps[c])));
}

// A grid_A file read as a stream (no JSON document in memory): exactly the keys x, y, z, Ax, Ay, Az, each an array
// of numbers. Values are stored only while they can fit in the size limit; beyond it they are counted, so that the
// refusal states the size without holding the file: a node axis keeps at most kAxisCap values (more cannot fit the
// limit when the other two axes have their 2 nodes), and the potential at most limit/8 values in all. When the node
// arrays come before the potential (as the Python helper writes them), each potential array is reserved at its exact
// length nx ny nz and never reallocated; otherwise it grows by doubling, whose unused capacity is never touched (not
// resident). Measured, 8e6 nodes (183 MiB of potential): peak resident memory 204 MiB and 210 MiB.
class GridAFileReader : public nlohmann::json_sax<json> {
 public:
  static constexpr size_t kAxisCap = kGridABytesLimit / 96 + 1;
  std::vector<double> arr[6];  // x, y, z, Ax, Ay, Az
  size_t count[6] = {0, 0, 0, 0, 0, 0};
  bool seen[6] = {false, false, false, false, false, false};
  std::string error;  // the first problem (empty: none)
  bool number_integer(number_integer_t v) override { return value(static_cast<double>(v)); }
  bool number_unsigned(number_unsigned_t v) override { return value(static_cast<double>(v)); }
  bool number_float(number_float_t v, const string_t&) override { return value(v); }
  bool null() override { return fail("a value of a grid_A file is null"); }
  bool boolean(bool) override { return fail("a value of a grid_A file is a boolean"); }
  bool string(string_t&) override { return fail("a value of a grid_A file is a string (numbers only)"); }
  bool binary(binary_t&) override { return fail("binary data in a grid_A file"); }
  bool start_object(std::size_t) override {
    if (++depth == 1) return true;
    return fail("a grid_A file holds one object of arrays of numbers");
  }
  bool end_object() override {
    --depth;
    return true;
  }
  bool key(string_t& k) override {
    static const char* names[6] = {"x", "y", "z", "Ax", "Ay", "Az"};
    cur = -1;
    for (int i = 0; i < 6; ++i)
      if (k == names[i]) cur = i;
    if (cur < 0) return fail("unknown field '" + k + "'");
    seen[cur] = true;
    return true;
  }
  bool start_array(std::size_t) override {
    if (depth != 1 || cur < 0 || in_array) return fail("a grid_A file holds one object of arrays of numbers");
    in_array = true;
    cap[cur] = 0;
    if (cur >= 3 && seen[0] && seen[1] && seen[2] && arr[cur].empty()) {
      const double nn = double(count[0]) * double(count[1]) * double(count[2]);
      if (nn > 0 && 24 * nn <= double(kGridABytesLimit)) {
        cap[cur] = count[0] * count[1] * count[2];
        arr[cur].reserve(cap[cur]);
      }
    }
    return true;
  }
  bool end_array() override {
    in_array = false;
    cur = -1;
    return true;
  }
  bool parse_error(std::size_t pos, const std::string&, const nlohmann::detail::exception& e) override {
    return fail(strcat("not valid JSON at byte ", pos, ": ", e.what()));
  }

 private:
  int depth = 0, cur = -1;
  bool in_array = false;
  size_t stored = 0;                    // doubles of the potential stored
  size_t cap[6] = {0, 0, 0, 0, 0, 0};  // a potential array's reserved length (0: none)
  bool fail(const std::string& what) {
    if (error.empty()) error = what;
    return false;
  }
  bool value(double v) {
    if (!in_array || cur < 0) return fail("a grid_A file holds one object of arrays of numbers");
    ++count[cur];
    if (cur < 3) {
      if (arr[cur].size() < kAxisCap) arr[cur].push_back(v);
    } else if (stored < kGridABytesLimit / 8 && (cap[cur] == 0 || arr[cur].size() < cap[cur])) {
      arr[cur].push_back(v);  // past the limit (or the reserved length) the potential is counted, not stored
      ++stored;
    }
    return true;
  }
};

void read_grid_A_file(const std::string& file, const std::string& where, Background& b) {
  std::ifstream in(file, std::ios::binary);
  if (!in)
    throw Error(strcat("cannot read the grid_A file '", file, "'"), where,
                "Give an absolute path, or one relative to the working directory (as mesh.file).");
  GridAFileReader r;
  const bool ok = json::sax_parse(in, &r);
  if (!ok || !r.error.empty())
    throw Error(strcat("the grid_A file '", file, "': ", r.error.empty() ? "not valid JSON" : r.error), where,
                "The file holds exactly the keys x, y, z, Ax, Ay, Az, each an array of numbers.");
  static const char* names[6] = {"x", "y", "z", "Ax", "Ay", "Az"};
  for (int i = 0; i < 6; ++i)
    if (!r.seen[i]) throw Error(strcat("the grid_A file lacks '", names[i], "'"), where);
  if (r.count[0] > r.arr[0].size() || r.count[1] > r.arr[1].size() || r.count[2] > r.arr[2].size()) {
    // a node axis longer than the reader keeps: too large unless another axis lacks its 2 nodes
    for (int d = 0; d < 3; ++d)
      if (r.count[d] < 2)
        throw Error(strcat("grid_A needs at least 2 nodes along ", names[d], " (got ", r.count[d], ")"),
                    strcat(where, "/", names[d]));
    const double nn = double(r.count[0]) * double(r.count[1]) * double(r.count[2]);
    throw Error(strcat("the grid_A background needs ", 24 * nn, " bytes per MPI rank (24 per node, ", nn,
                       " nodes), above the limit of ", kGridABytesLimit, " bytes"),
                where, "Coarsen the grid or restrict its box to the region the design needs.",
                model::codes::background_grid_too_large,
                json{{"bytes_needed", 24 * nn}, {"bytes_limit", kGridABytesLimit}, {"nodes", nn}}.dump());
  }
  b.x = std::move(r.arr[0]);
  b.y = std::move(r.arr[1]);
  b.z = std::move(r.arr[2]);
  const size_t len[3] = {r.count[3], r.count[4], r.count[5]};
  check_grid_A_shape(b, len, where);
  b.Ax = std::make_shared<std::vector<double>>(std::move(r.arr[3]));
  b.Ay = std::make_shared<std::vector<double>>(std::move(r.arr[4]));
  b.Az = std::make_shared<std::vector<double>>(std::move(r.arr[5]));
}

Background parse_background(const Node& n, bool in_sum) {
  if (!n.j.is_object()) throw Error("expected an object", n.path);
  Background b;
  b.path = n.path;
  auto is_kind = [](const std::string& k) {
    return k == "uniform" || k == "grid" || k == "loop" || k == "dipole" || k == "grid_A" || k == "sum";
  };
  // without a known kind, an unknown key is reported first (against every kind's keys), then the type
  if (!(n.has("type") && n.j.at("type").is_string() && is_kind(n.j.at("type").get<std::string>())))
    n.only({"type", "scale", "psi", "source", "notes", "Bz", "B", "axis", "center", "r", "z", "Br", "Bz_grid",
            "interpolation", "radius", "ampere_turns", "moment_A_m2", "x", "y", "Ax", "Ay", "Az", "file", "gauge",
            "terms"});
  b.type = n.req_str("type");
  const std::string& t = b.type;
  if (!is_kind(t))
    throw Error(strcat("background type must be ", kBackgroundKinds, " (got '", t, "')"), n.path + "/type");
  if (t == "uniform")
    n.only({"type", "scale", "psi", "source", "notes", "Bz", "B", "axis", "center"});
  else if (t == "grid")
    n.only({"type", "scale", "psi", "source", "notes", "r", "z", "Br", "Bz_grid", "interpolation", "center", "axis"});
  else if (t == "loop")
    n.only({"type", "scale", "psi", "source", "notes", "center", "axis", "radius", "ampere_turns"});
  else if (t == "dipole")
    n.only({"type", "scale", "psi", "source", "notes", "center", "moment_A_m2"});
  else if (t == "grid_A")
    n.only({"type", "scale", "psi", "source", "notes", "x", "y", "z", "Ax", "Ay", "Az", "file", "gauge"});
  else
    n.only({"type", "scale", "psi", "source", "notes", "terms"});
  b.scale = n.num("scale", 1.0);
  b.psi = n.boolean("psi", true);
  if (n.has("center")) {
    bg_vec3(n.at("center"), b.center);
    b.has_center = true;
  }
  if (n.has("axis")) {
    bg_vec3(n.at("axis"), b.axis);
    bg_nonzero(b.axis, n.path + "/axis", "axis");
    b.has_axis = true;
  }
  if (t == "uniform") {
    if (n.has("Bz") && n.has("B"))
      throw Error("a uniform background takes either Bz (the field along `axis`) or B (the field vector), not both",
                  n.path);
    if (n.has("B")) {
      if (n.has("axis"))
        throw Error("a uniform background given by the vector B takes no axis: its axis is the direction of B",
                    n.path + "/axis", "Drop `axis`, or give the field as Bz along `axis`.");
      bg_vec3(n.at("B"), b.B);
      bg_nonzero(b.B, n.path + "/B", "B");
      b.has_B = true;
    } else {
      b.Bz = n.req_num("Bz");
    }
  } else if (t == "grid") {
    b.interpolation = n.str("interpolation", "hermite");
    if (b.interpolation != "hermite" && b.interpolation != "bilinear")
      throw Error("background.interpolation must be \"hermite\" or \"bilinear\"", n.path + "/interpolation");
    b.r = bg_numbers(n.at("r"));
    b.z = bg_numbers(n.at("z"));
    b.Br = bg_numbers(n.at("Br"));
    b.Bz_grid = bg_numbers(n.at("Bz_grid"));
    const size_t nr = b.r.size(), nz = b.z.size();
    if (nr < 2 || nz < 2 || b.Br.size() != nr * nz || b.Bz_grid.size() != nr * nz)
      throw Error("background grid needs r (nr >= 2), z (nz >= 2) and Br, Bz_grid with nr*nz values (row-major, z outer)",
                  n.path, "axionmultiphysics.background.from_comsol_table() builds this from a COMSOL (r, z, Br, Bz) export.");
    if (std::fabs(b.r[0]) > 1e-12) throw Error("background grid must start at r = 0", n.path + "/r");
    for (size_t i = 1; i < nr; ++i) if (!(b.r[i] > b.r[i - 1])) throw Error("r must increase", n.path + "/r");
    for (size_t i = 1; i < nz; ++i) if (!(b.z[i] > b.z[i - 1])) throw Error("z must increase", n.path + "/z");
  } else if (t == "loop") {
    if (!n.has("center")) throw Error("missing required field 'center'", n.path);
    b.radius = n.req_num("radius");
    if (!(b.radius > 0) || !std::isfinite(b.radius))
      throw Error(strcat("the loop's radius must be positive (got ", b.radius, ")"), n.path + "/radius");
    b.ampere_turns = n.req_num("ampere_turns");
    if (!(b.ampere_turns != 0) || !std::isfinite(b.ampere_turns))
      throw Error("the loop's ampere_turns must be a non-zero number (its sign is the current's sense, right-handed "
                  "about `axis`)", n.path + "/ampere_turns");
  } else if (t == "dipole") {
    if (!n.has("center")) throw Error("missing required field 'center'", n.path);
    if (!n.has("moment_A_m2")) throw Error("missing required field 'moment_A_m2'", n.path);
    bg_vec3(n.at("moment_A_m2"), b.moment);
    bg_nonzero(b.moment, n.path + "/moment_A_m2", "moment_A_m2");
  } else if (t == "grid_A") {
    b.gauge = n.str("gauge", "unspecified");
    if (b.gauge == "coulomb")
      throw Error("grid_A gauge \"coulomb\" is not accepted: div A = 0 leaves the harmonic gradients free, and those "
                  "change the pickup flux",
                  n.path + "/gauge",
                  "Declare \"free_space\" only for the potential mu0/(4 pi) int J/|x - x'| of all the currents and "
                  "magnetization that make the field, with no boundary and zero at infinity (a solver with a finite "
                  "outer boundary does not give it, whatever its gauge); otherwise leave \"unspecified\" and set "
                  "\"psi\": false on the term, or remove the pickup.");
    if (b.gauge != "unspecified" && b.gauge != "free_space")
      throw Error("grid_A gauge must be \"unspecified\" or \"free_space\"", n.path + "/gauge");
    const bool inline_arrays = n.has("x") || n.has("y") || n.has("z") || n.has("Ax") || n.has("Ay") || n.has("Az");
    if (n.has("file")) {
      if (inline_arrays)
        throw Error("grid_A takes either the arrays x, y, z, Ax, Ay, Az or a `file` with them, not both", n.path);
      b.file = n.at("file").str();
      read_grid_A_file(b.file, n.path + "/file", b);
    } else {
      for (const char* k : {"x", "y", "z", "Ax", "Ay", "Az"})
        if (!n.has(k)) throw Error(strcat("missing required field '", k, "' (or give `file`)"), n.path);
      read_grid_A_arrays(n, b);
    }
  } else {  // sum
    if (in_sum)
      throw Error("a background sum cannot contain a sum", n.path, "Write its terms into the enclosing sum.",
                  model::codes::background_sum_unsupported, json{{"term", n.path}}.dump());
    Node ts = n.at("terms");
    if (!ts.j.is_array() || ts.j.empty()) throw Error("terms must be a non-empty array of background objects", ts.path);
    if (ts.j.size() > 256)
      throw Error(strcat("a background sum takes at most 256 terms (got ", ts.j.size(), ")"), ts.path,
                  "Give a coil of many turns as an (r, z) grid, or fewer loops at quadrature points of its section "
                  "(axionmultiphysics.background.coil_loops).",
                  model::codes::background_sum_unsupported, json{{"term", ts.path}, {"terms", ts.j.size()}}.dump());
    int grids = 0;
    for (size_t i = 0; i < ts.j.size(); ++i) {
      const Node tn = ts.at(i);
      if (tn.j.is_object() && tn.j.contains("type") && tn.j["type"] == "sum")
        throw Error("a background sum cannot contain a sum", tn.path, "Write its terms into the enclosing sum.",
                    model::codes::background_sum_unsupported, json{{"term", tn.path}}.dump());
      Background term = parse_background(tn, true);
      if (term.type == "grid" || term.type == "grid_A") {
        if (++grids > 1)
          throw Error("a background sum takes at most one grid term (grid or grid_A)", tn.path,
                      "Combine the tabulated fields into one grid, or give the other sources analytically.",
                      model::codes::background_sum_unsupported, json{{"term", tn.path}}.dump());
      }
      b.terms.push_back(std::move(term));
    }
  }
  canonicalize_background(b);
  // the legacy bilinear scheme (B not the curl of its A) is kept for the legacy grid alone: not placed, not in a sum
  if (t == "grid" && b.interpolation == "bilinear" && (b.has_center || b.has_axis || in_sum))
    throw Error(strcat("a bilinear background grid cannot be ", in_sum ? "a term of a sum" : "placed (center, axis)",
                       ": the legacy bilinear scheme is kept for the grid about the z axis through the origin only, "
                       "given alone"),
                n.path + "/interpolation", "Use \"interpolation\": \"hermite\" (the default).");
  return b;
}

}  // namespace

Background parse_background_block(const json& block) {
  static const ParamMap none;
  return parse_background(Node{block, "/background", &none}, false);
}

// The background against the rest of the document (after it is parsed): the designs and analyses that take only the
// default path, the axisymmetric engine's admissibility, and when the pickup flux is offered (decided here when the
// document fixes the domain sphere: a generated 3D mesh is centred at the origin with radius mesh.domain_radius).
static void check_background(Design& d) {
  const Background& b = d.background;
  if (b.type.empty() || b.legacy()) return;
  const BackgroundField bg(b);
  if (d.symmetry == "xsec" || d.symmetry == "planar")
    throw Error(strcat("a ", d.symmetry == "xsec" ? "cross-section" : "planar", " design takes only a uniform axial "
                       "background ({\"type\": \"uniform\", \"Bz\": ...})"),
                "/background");
  if (d.fullwave.enabled)
    throw Error("the full-wave background coupling has an exterior term for a uniform or grid background about the z "
                "axis only",
                "/fullwave",
                "Give the background as a uniform field (Bz) or an (r, z) grid about the z axis through the origin, or "
                "drop the 'fullwave' section to solve the static problem with this background.",
                model::codes::route_not_implemented, json{{"background", bg.describe()}}.dump());
  if (d.symmetry == "axisymmetric") {
    for (int k = 0; k < bg.n_terms(); ++k) {
      if (bg.term_axisymmetric_about_z(k)) continue;
      const std::string kind = bg.kind(k);
      json det = {{"kind", kind}};
      if (kind != "grid_A") {
        const BackgroundField::AxisInfo ax = bg.axis(k);
        det["center"] = {ax.point[0], ax.point[1], ax.point[2]};
        det["axis"] = {ax.dir[0], ax.dir[1], ax.dir[2]};
      }
      throw Error(strcat("the axisymmetric engine takes a background that is axisymmetric about the z axis, and this ",
                         kind, " is not",
                         kind == "grid_A" ? " (a grid of the vector potential never is)" : ""),
                  bg.term_path(k),
                  "Align the source with the z axis (its center on the axis, its axis, moment or field along z), or "
                  "solve the design in 3D (\"symmetry\": \"3d\").",
                  model::codes::background_not_axisymmetric, det.dump());
    }
  }
  // a point dipole inside the meshed domain, whatever the analysis (decided here when the document fixes the domain:
  // a generated mesh, centred at the origin in 3D and at (0, mesh.domain_center_z) in the axisymmetric engine)
  if (d.mesh.file.empty() && d.mesh.domain_radius > 0) {
    const double c0[3] = {0.0, 0.0, d.symmetry == "3d" ? 0.0 : d.mesh.domain_center_z};
    check_dipoles_outside(bg, c0, d.mesh.domain_radius);
  }
  if (!d.pickup) return;
  std::vector<std::string> excluded;
  for (int k = 0; k < bg.n_terms(); ++k)
    if (!bg.psi_enabled(k)) excluded.push_back(bg.term_path(k));
  if (!excluded.empty()) {
    std::string list;
    for (const std::string& p : excluded) list += (list.empty() ? "" : ", ") + p;
    append_finding(d, {EmFinding::Kind::warning,
                       Error(strcat("background term(s) ", list, " carry \"psi\": false: they act on the static problem "
                                    "and are left out of the pickup flux"),
                             "/background", "", model::codes::background_psi_term_excluded,
                             json{{"terms", excluded}}.dump())});
  }
  if (d.symmetry != "3d") return;
  const double c[3] = {0.0, 0.0, 0.0};
  const double R1 = d.mesh.file.empty() ? d.mesh.domain_radius : 0.0;
  std::vector<Error> warnings;
  check_psi_offered(b, bg, c, R1, warnings);
  for (Error& w : warnings) append_finding(d, {EmFinding::Kind::warning, std::move(w)});
}

// "solver": {"static": {...}}: the options of the static nonlinear solves (docs/design_format.md, "Solver options").
// Called after the background and the symmetry are known (two values depend on them).
static void parse_solver(const Node& n, Design& d) {
  n.only({"static"});
  d.solver.given = true;
  if (!n.has("static")) return;
  const Node s = n.at("static");
  s.only({"initial_guess", "continuation", "newton_rtol", "max_iterations", "gauge_refresh", "linear"});
  StaticSolverSpec& o = d.solver.statics;
  const bool is3d = d.symmetry == "3d";
  // an integer in [lo, hi] (a number or an expression over the parameters)
  auto integer = [&](const char* key, int lo, int hi, const std::string& what) {
    const Node v = s.at(key);
    double x = 0;
    try {
      x = v.num();
    } catch (const Error&) {
      x = std::nan("");
    }
    if (!(std::isfinite(x) && x == std::floor(x) && x >= lo && x <= hi))
      throw Error(strcat("solver.static.", key, " must be an integer from ", lo, " to ", hi, " (", what, ")"), v.path);
    return static_cast<int>(x);
  };
  if (s.has("initial_guess")) {
    const Node v = s.at("initial_guess");
    const std::string g = v.j.is_string() ? v.j.get<std::string>() : std::string();
    if (g != "zero" && g != "transparent" && g != "linear" && g != "secant_background")
      throw Error("solver.static.initial_guess must be \"zero\", \"transparent\", \"linear\" or \"secant_background\"",
                  v.path,
                  "\"zero\": the axisymmetric engine's start (its default); \"transparent\": iron at the vacuum "
                  "permeability; \"linear\": iron at its initial permeability; \"secant_background\": iron at its "
                  "secant permeability at the background field.");
    if (g == "zero" && is3d)
      throw Error("solver.static.initial_guess \"zero\" is the axisymmetric engine's start; a 3D solve starts from a "
                  "linear solve that keeps the superconducting bodies' offsets",
                  v.path, "Use \"transparent\", \"linear\" or \"secant_background\" in a 3D design.");
    if (g == "secant_background" && d.background.type.empty())
      throw Error("solver.static.initial_guess \"secant_background\" needs a background field: it is the linear solve "
                  "with iron at its secant permeability at the background",
                  v.path, "Add a 'background', or use \"linear\" or \"transparent\".");
    o.initial_guess = g;
  }
  if (s.has("continuation")) {
    const Node c = s.at("continuation");
    o.continuation_given = true;
    if (c.j.is_string()) {
      if (c.j.get<std::string>() != "auto")
        throw Error("solver.static.continuation must be \"auto\" or an explicit schedule "
                    "{\"scale\": \"sources\", \"factors\": [...]}",
                    c.path, "\"auto\" (the default) continues in the drive only after an iteration cap; "
                            "{\"scale\": \"sources\", \"factors\": [1]} switches continuation off.");
      o.continuation_auto = true;
    } else if (c.j.is_object()) {
      c.only({"scale", "factors"});
      if (!c.has("scale"))
        throw Error("solver.static.continuation needs \"scale\": \"sources\" (every drive of the design is scaled by "
                    "the factors)",
                    c.path, "Example: {\"scale\": \"sources\", \"factors\": [0.25, 0.5, 1]}.");
      const Node sc = c.at("scale");
      if (!sc.j.is_string() || sc.j.get<std::string>() != "sources")
        throw Error("solver.static.continuation.scale must be \"sources\" (every drive of the design: windings, "
                    "background, superconductors' fluxoids and net currents, circuit targets)",
                    sc.path);
      const std::string fp = c.path + "/factors";
      if (!c.has("factors") || !c.j.at("factors").is_array() || c.j.at("factors").empty())
        throw Error("solver.static.continuation.factors must be a non-empty list of drive factors in (0, 1], strictly "
                    "increasing, the last exactly 1",
                    fp, "Example: [0.25, 0.5, 1]; [1] is a single stage at the full drive (continuation off).");
      const Node fa = c.at("factors");
      std::vector<double> f;
      for (size_t i = 0; i < fa.j.size(); ++i) {
        const double x = fa.at(i).num();
        if (!(x > 0.0 && x <= 1.0) || (!f.empty() && !(x > f.back())))
          throw Error(strcat("solver.static.continuation.factors must be strictly increasing in (0, 1] (factor ", i,
                             " is ", x, ")"),
                      fp, "Example: [0.25, 0.5, 1].");
        f.push_back(x);
      }
      if (f.back() != 1.0)
        throw Error(strcat("solver.static.continuation.factors must end at the full drive, exactly 1 (the last is ",
                           f.back(), ")"),
                    fp, "Example: [0.25, 0.5, 1].");
      o.continuation_auto = false;
      o.factors = f;
    } else {
      throw Error("solver.static.continuation must be \"auto\" or an object {\"scale\": \"sources\", \"factors\": [...]}",
                  c.path);
    }
  }
  if (s.has("newton_rtol")) {
    const Node v = s.at("newton_rtol");
    double x = 0;
    try {
      x = v.num();
    } catch (const Error&) {
      x = std::nan("");
    }
    if (!(x > 0.0 && x <= 1e-3))
      throw Error("solver.static.newton_rtol must be a number in (0, 1e-3]: the relative residual at which a Newton "
                  "stage converges",
                  v.path, "Leave it out for each engine's own stopping rule.");
    o.newton_rtol = x;
  }
  if (s.has("max_iterations")) o.max_iterations = integer("max_iterations", 1, 1000, "the Newton iterations per stage");
  if (s.has("gauge_refresh")) {
    if (!is3d)
      throw Error("solver.static.gauge_refresh applies to 3D designs only (the axisymmetric engine has no gauge mass)",
                  s.path + "/gauge_refresh", "Remove it from this design.");
    o.gauge_refresh = integer("gauge_refresh", 0, 3,
                              "the most proximal gauge-refresh stages, forced; 0 forbids them (default: automatic)");
  }
  if (s.has("linear")) {
    const Node l = s.at("linear");
    if (!is3d)
      throw Error("solver.static.linear applies to 3D designs only (the axisymmetric engine factorizes its Newton "
                  "tangent directly: its linear solves have no tolerance, preconditioner or Krylov method to choose)",
                  l.path, "Remove it from this design.");
    if (!l.j.is_object())
      throw Error("solver.static.linear must be an object {\"tolerance\", \"preconditioner\", \"krylov\", "
                  "\"lagging\"} (each optional)",
                  l.path, "Example: {\"tolerance\": \"eisenstat_walker\", \"lagging\": 3}; {} keeps every default and "
                          "records the cost of the linear solves.");
    l.only({"tolerance", "preconditioner", "krylov", "lagging", "eta_max"});
    LinearSolveSpec& ls = o.linear;
    ls.given = true;
    // one of two names
    auto choice = [&](const char* key, const char* a, const char* b, const std::string& what) {
      const Node v = l.at(key);
      const std::string x = v.j.is_string() ? v.j.get<std::string>() : std::string();
      if (x != a && x != b)
        throw Error(strcat("solver.static.linear.", key, " must be \"", a, "\" or \"", b, "\""), v.path, what);
      return x;
    };
    ls.tolerance_given = l.has("tolerance");
    if (l.has("tolerance"))
      ls.tolerance = choice("tolerance", "fixed", "eisenstat_walker",
                            "\"fixed\" (the default): every Newton step solved to the solver's tolerance (1e-11); "
                            "\"eisenstat_walker\": loose early steps, tighter as the residual falls (inexact Newton).");
    if (l.has("preconditioner"))
      ls.preconditioner = choice("preconditioner", "tangent", "secant",
                                 "\"tangent\" (the default): AMS built on the Newton tangent being solved; \"secant\": "
                                 "AMS built on the isotropic secant operator at the same iterate.");
    ls.krylov_given = l.has("krylov");
    if (l.has("krylov"))
      ls.krylov = choice("krylov", "pcg", "fgmres",
                         "\"pcg\" (the default): conjugate gradients; \"fgmres\": flexible GMRES (restart 50).");
    if (l.has("lagging")) {
      const Node v = l.at("lagging");
      const double x = v.j.is_number() ? v.j.get<double>() : std::nan("");
      if (!(std::isfinite(x) && (x == 0.0 || (x >= 1.0 && x <= 100.0))))
        throw Error("solver.static.linear.lagging must be 0 (an AMS hierarchy built for every Newton step) or a number "
                    "from 1 to 100 (the lagging factor)",
                    v.path,
                    "With lagging f the hierarchy is kept while a step's Krylov iterations per requested decade stay at "
                    "or below f times those of the step that built it; 3 is a common choice.");
      ls.lagging = x;
    }
    if (l.has("eta_max")) {
      const Node v = l.at("eta_max");
      const double x = v.j.is_number() ? v.j.get<double>() : std::nan("");
      if (!(std::isfinite(x) && x > 0.0 && x < 1.0))
        throw Error("solver.static.linear.eta_max must be a number in (0, 1): the largest forcing term of the inexact "
                    "Newton steps (and the first)",
                    v.path,
                    "1e-2 (the default) was measured to converge where Eisenstat and Walker's 0.9 does not (a sharp "
                    "knee); docs/validation/ams_robustness.md, \"Nonlinear static solves\".");
      ls.eta_max = x;
    }
  }
}

Design parse_design(const json& doc) {
  // The switch between the two parsers (design note 3.2): a model document never reaches the electromagnetic parser.
  // The entry points that take one, or refuse one by name, test it before they call this; this is the backstop, which
  // cannot name its caller.  A section of a model document without "physics" is named before any unknown key.
  if (is_model_document(doc)) throw model::msg::em_only_operation(doc, nullptr);
  for (const char* key : {"domains", "boundaries", "reactions", "couplings", "study", "outputs"})
    if (doc.contains(key)) throw model::msg::section_needs_physics(key);
  Design d;
  d.source = doc;
  ParamMap none;
  Node root{doc, "", &none};
  root.only({"schema", "name", "description", "symmetry", "parameters", "materials", "conductors", "regions",
             "curves", "windings", "circuits", "superconductors", "pickup", "background", "fullwave", "cavity", "hts",
             "electrostatics", "benchmarks", "scan", "cost", "mesh", "mechanics", "thermal", "solver", "notes"});
  d.schema = root.str("schema", d.schema);
  if (d.schema != "axionmultiphysics.design/1") {
    throw Error("unsupported schema '" + d.schema + "'", "/schema", "This version reads \"axionmultiphysics.design/1\".");
  }
  d.name = root.req_str("name");
  d.description = root.str("description", "");
  d.symmetry = root.str("symmetry", "axisymmetric");
  if (d.symmetry != "axisymmetric" && d.symmetry != "3d" && d.symmetry != "xsec" && d.symmetry != "planar") {
    throw Error("symmetry must be 'axisymmetric', '3d', 'xsec' or 'planar'", "/symmetry",
                "\"xsec\": the (x, y) cross-section of a z-uniform cavity (TM_z/TE_z modes; docs/design_format.md); "
                "\"planar\": a 2D (x, y) full-wave model on an imported mesh (e.g. a COMSOL 2D import).");
  }
  if (d.symmetry == "planar" && !(root.has("mesh") && doc.at("mesh").contains("file")))
    throw Error("a planar 2D design needs an imported mesh (mesh.file and mesh.info_file)", "/symmetry",
                "Planar designs are produced by axmp import-comsol from COMSOL 2D models; there is no planar mesher.");
  const bool is3d = d.symmetry == "3d";
  const bool isxs = d.symmetry == "xsec";
  PlanarGuard planar_guard(isxs);
  if (isxs) {
    for (const char* key : {"windings", "circuits", "superconductors", "pickup", "hts", "electrostatics", "mechanics",
                            "thermal", "benchmarks", "scan", "cost", "solver"}) {
      if (root.has(key))
        throw Error(strcat("'", key, "' is not supported in a cross-section (\"symmetry\": \"xsec\") design"),
                    strcat("/", key),
                    "A cross-section design is a z-uniform cavity: regions, curves, materials, fullwave (modes, "
                    "families, target_f_Hz), cavity, background (uniform Bz) and mesh.");
    }
    if (!root.has("cavity"))
      throw Error("a cross-section (\"symmetry\": \"xsec\") design needs a 'cavity' section", "/cavity",
                  "Add \"cavity\": {} (optionally interior_point [x, y], wall_material, length).");
    if (!root.has("fullwave"))
      throw Error("a cross-section design needs 'fullwave' with the number of modes", "/fullwave",
                  "Add \"fullwave\": {\"modes\": 6}.");
  }

  // parameters
  if (root.has("parameters")) {
    const json& p = doc.at("parameters");
    if (!p.is_object()) throw Error("parameters must be an object of name: value", "/parameters");
    std::map<std::string, std::string> defs;
    for (auto it = p.begin(); it != p.end(); ++it) {
      if (it.value().is_number()) {
        std::ostringstream os;
        os.precision(17);
        os << it.value().get<double>();
        defs[it.key()] = os.str();
      } else if (it.value().is_string()) {
        defs[it.key()] = it.value().get<std::string>();
      } else {
        throw Error("parameter values must be numbers or expression strings", "/parameters/" + it.key());
      }
    }
    d.parameters = resolve_params(defs, "/parameters");
  }
  const ParamMap* P = &d.parameters;
  Node r{doc, "", P};

  // materials
  d.materials = builtin_materials();
  if (r.has("materials")) {
    Node m = r.at("materials");
    if (!m.j.is_object()) throw Error("materials must be an object of name: definition", m.path);
    for (auto it = m.j.begin(); it != m.j.end(); ++it) {
      d.materials[it.key()] = parse_material(it.key(), m.at(it.key()));
      for (const Error& w : d.materials[it.key()].bh.warnings) append_finding(d, {EmFinding::Kind::warning, w});
    }
  }

  // conductors (critical surfaces); built-ins are always available and may be overridden by name
  d.conductors = builtin_conductors();
  if (r.has("conductors")) {
    Node cs = r.at("conductors");
    if (!cs.j.is_object()) throw Error("conductors must be an object of name: definition", cs.path);
    for (auto it = cs.j.begin(); it != cs.j.end(); ++it) {
      auto bi = d.conductors.find(it.key());
      Conductor base = bi != d.conductors.end() ? bi->second : Conductor();
      d.conductors[it.key()] = parse_conductor(it.key(), cs.at(it.key()), base);
    }
  }
  auto known_conductor = [&](const std::string& n, const std::string& path) {
    if (!d.conductors.count(n)) {
      std::string list;
      for (auto& kv : d.conductors) list += (list.empty() ? "" : ", ") + kv.first;
      throw Error("unknown conductor '" + n + "'", path,
                  "Define it under \"conductors\" or use one of: " + list + ".");
    }
  };

  std::set<std::string> names;
  // Names the mesher and the solvers use for the parts of the domain that no region describes.  A user
  // region of the same name would shadow them: without this check, a dielectric shell named "air" would be
  // silently treated as vacuum by the electrostatic and mechanical analyses (-30 % on the capacitance
  // of a sphere inside such a shell, with no warning).
  static const char* kReservedRegionNames[] = {"air", "infinity_shell"};
  auto unique_name = [&](const std::string& n, const std::string& path) {
    if (n.empty()) throw Error("names must be non-empty", path);
    for (const char* rsv : kReservedRegionNames) {
      if (n == rsv) {
        throw Error("'" + n + "' is a reserved region name", path,
                    std::string("The solvers use \"air\" for the background outside every named region "
                                "and \"infinity_shell\" for the 3D open-boundary shell; a region of that "
                                "name would be treated as vacuum. Rename it (e.g. \"") + n + "_region\").");
      }
    }
    if (!names.insert(n).second) throw Error("duplicate name '" + n + "'", path, "Region and curve names must be unique.");
  };
  auto known_material = [&](const std::string& n, const std::string& path) {
    if (!d.materials.count(n)) {
      std::string list;
      for (auto& kv : d.materials) list += (list.empty() ? "" : ", ") + kv.first;
      throw Error("unknown material '" + n + "'", path, "Define it under \"materials\" or use one of: " + list + ".");
    }
  };

  // regions
  if (r.has("regions")) {
    Node rs = r.at("regions");
    if (!rs.j.is_array()) throw Error("regions must be a list", rs.path);
    for (size_t i = 0; i < rs.j.size(); ++i) {
      Node n = rs.at(i);
      n.only({"name", "shape", "solid", "material", "mesh_size", "surface_size", "enabled", "notes"});
      Region g;
      g.name = n.req_str("name");
      unique_name(g.name, n.path + "/name");
      // optional parametric switch: the region exists only if `enabled` evaluates to nonzero
      if (n.has("enabled")) {
        const Node en = n.at("enabled");
        const bool on = en.j.is_boolean() ? en.j.get<bool>() : en.num() != 0.0;
        if (!on) {
          d.disabled_regions.push_back(g.name);
          continue;
        }
      }
      if (is3d) {
        if (!n.has("solid")) throw Error("3D regions need a 'solid'", n.path, "e.g. {\"cylinder\": {...}} or {\"revolve\": {\"profile\": SHAPE}}.");
        g.solid = parse_solid(n.at("solid"));
      } else {
        if (!n.has("shape"))
          throw Error(isxs ? "cross-section regions need a 'shape' in the (x, y) plane"
                           : "axisymmetric regions need a 'shape' in the (r, z) half-plane", n.path);
        g.shape = parse_shape(n.at("shape"));
      }
      g.material = n.str("material", "vacuum");
      known_material(g.material, n.path + "/material");
      if (isxs && d.materials.at(g.material).kind == MaterialKind::Iron)
        throw Error("a material of kind soft_magnetic (or iron) is not supported in a cross-section (xsec) cavity "
                    "design",
                    n.path + "/material",
                    "Use a conductor (PEC rod or wall), or a linear material (eps_r, mu_r, tan_delta).");
      g.mesh_size = n.num("mesh_size", 0.0);
      if (g.mesh_size < 0) throw Error("mesh_size must be > 0 (or absent for automatic)", n.path + "/mesh_size");
      g.surface_size = n.num("surface_size", 0.0);
      if (g.surface_size < 0)
        throw Error("surface_size must be > 0 (or absent for automatic)", n.path + "/surface_size",
                    "surface_size refines the mesh at and near this region's own boundary.");
      d.regions.push_back(std::move(g));
    }
  }
  // curves
  if (r.has("curves")) {
    Node cs = r.at("curves");
    if (!cs.j.is_array()) throw Error("curves must be a list", cs.path);
    for (size_t i = 0; i < cs.j.size(); ++i) {
      Node n = cs.at(i);
      n.only({"name", "path", "material", "thickness", "mesh_size", "surface_size", "notes"});
      Curve c;
      c.name = n.req_str("name");
      unique_name(c.name, n.path + "/name");
      c.path = parse_path(n.at("path"));
      c.material = n.str("material", "superconductor");
      known_material(c.material, n.path + "/material");
      const Material& cm = d.materials.at(c.material);
      const auto k = cm.kind;
      if (n.has("thickness")) {
        // a thin magnetic layer (docs/physics/thin_magnetic_layer.md)
        c.thickness = n.num("thickness", 0.0);
        if (!(c.thickness > 0) || !std::isfinite(c.thickness))
          throw Error(strcat("curve '", c.name, "': thickness must be a positive length in metres (got ",
                             c.thickness, ")"),
                      n.path + "/thickness",
                      "Give the layer's physical thickness d, e.g. \"thickness\": 0.002 for a 2 mm shield.");
        if (k == MaterialKind::Iron)
          throw Error(strcat("curve '", c.name, "': a thin magnetic layer must be a linear material; '", c.material,
                             "' is of kind ", material_kind_label(cm),
                             " (a B-H law), and saturating layers are not modelled"),
                      n.path + "/material",
                      "Use a material {\"kind\": \"linear\", \"mu_r\": ...} (the engine reports the layer's "
                      "peak B for a saturation check), or mesh the shield through its thickness as a soft_magnetic "
                      "region.");
        if (k != MaterialKind::Linear)
          throw Error(strcat("curve '", c.name, "' has a thickness, so it is a thin magnetic layer, but its material '",
                             c.material, "' is not a linear magnetic material"),
                      n.path + "/material",
                      "A thin layer needs {\"kind\": \"linear\", \"mu_r\": ...} with mu_r > 1. Superconducting and "
                      "conducting sheets take no thickness: remove it.");
        if (!(cm.mu_r > 1))
          throw Error(strcat("curve '", c.name, "': the thin-layer material '", c.material, "' has mu_r = ", cm.mu_r,
                             ", but a thin magnetic layer needs mu_r > 1"),
                      n.path + "/material",
                      "mu_r = 1 is no layer at all (remove the curve); a diamagnetic layer is not modelled.");
      } else if (k != MaterialKind::Superconductor && k != MaterialKind::Conductor) {
        throw Error(k == MaterialKind::Linear
                        ? strcat("curve '", c.name, "' is made of the linear material '", c.material,
                                 "' but has no thickness")
                        : std::string("a zero-thickness curve must be a superconductor or conductor sheet"),
                    n.path + "/material",
                    k == MaterialKind::Linear
                        ? "Give \"thickness\" (m) to make it a thin magnetic layer (docs/physics/thin_magnetic_layer.md), "
                          "or model the part as a region with a shape."
                        : "Model magnetic or vacuum parts as regions with a shape, or as a thin layer (a linear "
                          "material with \"thickness\").");
      }
      c.mesh_size = n.num("mesh_size", 0.0);
      if (c.mesh_size < 0) throw Error("mesh_size must be > 0 (or absent for automatic)", n.path + "/mesh_size");
      c.surface_size = n.num("surface_size", 0.0);
      if (c.surface_size < 0)
        throw Error("surface_size must be > 0 (or absent for automatic)", n.path + "/surface_size",
                    "surface_size refines the mesh at and near this sheet.");
      d.curves.push_back(std::move(c));
    }
  }
  if (d.regions.empty() && d.curves.empty()) {
    throw Error("the design has no regions or curves", "/regions", "Add at least one region, e.g. a winding.");
  }

  // windings
  if (r.has("windings")) {
    Node ws = r.at("windings");
    for (size_t i = 0; i < ws.j.size(); ++i) {
      Node n = ws.at(i);
      n.only({"name", "region", "type", "ampere_turns", "circuit", "turns", "axis", "conductor", "notes"});
      Winding w;
      w.region = n.req_str("region");
      w.name = n.str("name", w.region);
      w.circuit = n.str("circuit", "");
      w.conductor = n.str("conductor", "");
      if (!w.conductor.empty()) known_conductor(w.conductor, n.path + "/conductor");
      if (!d.find_region(w.region)) {
        const bool off = std::count(d.disabled_regions.begin(), d.disabled_regions.end(), w.region) > 0;
        throw Error("winding refers to " + std::string(off ? "disabled" : "unknown") + " region '" + w.region + "'",
                    n.path + "/region", off ? "The region's 'enabled' expression evaluates to 0." : "");
      }
      std::string t = n.req_str("type");
      if (t == "azimuthal") w.type = WindingType::Azimuthal;
      else if (t == "poloidal") w.type = WindingType::Poloidal;
      else if (t == "loop" && is3d) w.type = WindingType::Loop;
      else throw Error(std::string("winding type must be 'azimuthal' or 'poloidal'") + (is3d ? " or 'loop'" : ""),
                       n.path + "/type",
                       "azimuthal: current circulates around the symmetry axis (solenoid/CORE magnet). "
                       "poloidal: current loops around the region's cross-section (toroid magnet). "
                       "loop (3D): a harmonic current around the region's single loop (racetrack, saddle or any "
                       "closed coil), right-handed about axis.direction.");
      if (n.has("axis")) {  // also for windings in a circuit
        Node ax = n.at("axis");
        ax.only({"origin", "direction"});
        if (ax.has("origin")) w.axis_origin = vec3(ax.at("origin"));
        if (ax.has("direction")) w.axis_direction = vec3(ax.at("direction"));
      }
      if (w.circuit.empty()) {
      w.ampere_turns = n.req_num("ampere_turns");
        if (n.has("turns")) throw Error("'turns' requires 'circuit'", n.path + "/turns",
                                        "A standalone winding takes ampere_turns; windings in a circuit take turns.");
      } else {
        w.turns = n.req_num("turns");
        if (n.has("ampere_turns")) throw Error("a winding in a circuit takes 'turns', not 'ampere_turns'",
                                               n.path + "/ampere_turns", "The circuit sets the current.");
        if (w.turns == 0) throw Error("turns must be nonzero", n.path + "/turns");
      }
      auto mk = d.material_of_region(w.region).kind;
      if (mk == MaterialKind::Superconductor || mk == MaterialKind::Iron) {
        throw Error("a winding region must be magnetically vacuum-like (material 'winding')", n.path + "/region");
      }
      d.windings.push_back(w);
    }
  }

  // circuits
  if (r.has("circuits")) {
    Node cs = r.at("circuits");
    std::set<std::string> cn;
    for (size_t i = 0; i < cs.j.size(); ++i) {
      Node n = cs.at(i);
      n.only({"name", "type", "current", "flux_linkage", "notes"});
      Circuit c;
      c.name = n.req_str("name");
      if (!cn.insert(c.name).second) throw Error("duplicate circuit name '" + c.name + "'", n.path + "/name");
      std::string t = n.str("type", "persistent");
      if (t == "persistent") {
        c.kind = Circuit::Kind::Persistent;
        c.flux_linkage = n.num("flux_linkage", 0.0);
      } else if (t == "current") {
        c.kind = Circuit::Kind::Current;
        c.current = n.req_num("current");
      } else {
        throw Error("circuit type must be 'persistent' or 'current'", n.path + "/type",
                    "persistent: closed superconducting loop that conserves its flux linkage (passive "
                    "cancellation coils); current: powered by a supply at a fixed current.");
      }
      d.circuits.push_back(c);
    }
  }
  for (size_t i = 0; i < d.windings.size(); ++i) {
    auto& w = d.windings[i];
    if (w.circuit.empty()) continue;
    bool found = false;
    for (auto& c : d.circuits) {
      if (c.name != w.circuit) continue;
      found = true;
      if (c.kind == Circuit::Kind::Persistent && w.type != WindingType::Azimuthal) {
        throw Error("persistent circuits currently support azimuthal windings only", strcat("/windings/", i),
                    "Toroidal (poloidal) persistent windings arrive with the 3D solver.");
      }
    }
    if (!found) throw Error("winding refers to unknown circuit '" + w.circuit + "'", strcat("/windings/", i, "/circuit"),
                            "Define it under \"circuits\".");
  }

  // superconductor states
  std::set<std::string> sc_named;
  if (r.has("superconductors")) {
    Node ss = r.at("superconductors");
    for (size_t i = 0; i < ss.j.size(); ++i) {
      Node n = ss.at(i);
      n.only({"body", "azimuthal", "poloidal", "azimuthal_slit", "axis", "notes"});
      Superconductor s;
      s.body = n.req_str("body");
      if (!d.find_region(s.body) && !d.find_curve(s.body)) {
        throw Error("unknown superconducting body '" + s.body + "'", n.path + "/body");
      }
      if (d.material_of_region(s.body).kind != MaterialKind::Superconductor) {
        throw Error("body '" + s.body + "' is not made of a superconductor", n.path + "/body");
      }
      if (n.has("azimuthal")) s.azimuthal = parse_constraint(n.at("azimuthal"));
      if (n.has("poloidal")) s.poloidal = parse_constraint(n.at("poloidal"));
      s.azimuthal_slit = n.boolean("azimuthal_slit", false);
      if (n.has("axis")) {
        if (!is3d) throw Error("superconductor axis is for 3D designs (axisymmetric bodies use the z axis)", n.path + "/axis");
        Node ax = n.at("axis");
        ax.only({"origin", "direction"});
        s.has_axis = true;
        if (ax.has("origin")) s.axis_origin = vec3(ax.at("origin"));
        if (ax.has("direction")) s.axis_direction = vec3(ax.at("direction"));
        const auto& a = s.axis_direction;
        if (!(a.x * a.x + a.y * a.y + a.z * a.z > 0)) throw Error("axis direction must be nonzero", ax.path + "/direction");
      }
      if (s.azimuthal_slit && s.azimuthal.kind == Constraint::Kind::Flux) {
        throw Error("a body with an azimuthal slit cannot hold a fixed azimuthal flux", n.path,
                    "A slit body carries no net azimuthal current: use {\"net_current\": 0}.");
      }
      sc_named.insert(s.body);
      d.superconductors.push_back(s);
    }
  }
  // Every superconducting region/curve gets a default state.
  for (auto& g : d.regions) {
    if (d.materials.at(g.material).kind == MaterialKind::Superconductor && !sc_named.count(g.name)) {
      Superconductor s;
      s.body = g.name;
      d.superconductors.push_back(s);
    }
  }
  for (auto& c : d.curves) {
    if (d.materials.at(c.material).kind == MaterialKind::Superconductor && !sc_named.count(c.name)) {
      Superconductor s;
      s.body = c.name;
      d.superconductors.push_back(s);
    }
  }

  // pickup
  if (r.has("pickup")) {
    Node n = r.at("pickup");
    n.only({"type", "conductor", "port", "port_boundary", "inside_point", "toward", "notes"});
    Pickup p;
    std::string t = n.req_str("type");
    if (t == "azimuthal") {
      p.kind = Pickup::Kind::Azimuthal;
      p.conductor = n.req_str("conductor");
      if (!d.find_region(p.conductor) && !d.find_curve(p.conductor)) {
        throw Error("pickup conductor '" + p.conductor + "' is not a region or curve", n.path + "/conductor");
      }
      auto mk = d.material_of_region(p.conductor).kind;
      if (mk != MaterialKind::Superconductor && mk != MaterialKind::Conductor) {
        throw Error("pickup conductor must be a superconductor or conductor", n.path + "/conductor");
      }
    } else if (t == "poloidal") {
      p.kind = Pickup::Kind::Poloidal;
      p.port = n.req_str("port");
      if (!d.find_region(p.port)) {
        throw Error("pickup port '" + p.port + "' is not a region", n.path + "/port",
                    "The port is a small vacuum region spanning the readout gap between two conductors.");
      }
      if (n.has("inside_point")) p.inside_point = n.at("inside_point").vec2();
    } else if (t == "port") {
      p.kind = Pickup::Kind::Port;
      if (n.has("port") == n.has("port_boundary"))
        throw Error("a port pickup needs exactly one of 'port' (a gap region) and 'port_boundary' (a boundary group "
                    "of type \"port\" in mesh.info_file)", n.path,
                    "port_boundary is the surface (lumped-port) feed of imported meshes, e.g. a COMSOL import.");
      if (n.has("port")) {
        p.port = n.req_str("port");
        if (!d.find_region(p.port)) throw Error("pickup port '" + p.port + "' is not a region", n.path + "/port");
      } else {
        p.port_boundary = n.req_str("port_boundary");
        if (p.port_boundary.empty()) throw Error("port_boundary must name a boundary group", n.path + "/port_boundary");
      }
      if (n.has("toward")) p.toward = vec3(n.at("toward"));
    } else {
      throw Error("pickup type must be 'azimuthal', 'poloidal' or 'port'", n.path + "/type",
                  "azimuthal: readout current circulates around the axis on a slit superconductor (toroid sheath). "
                  "poloidal: readout current flows across a gap between conductors (coax, CORE neck).");
    }
    d.pickup = p;
  }

  // background field
  if (r.has("background")) d.background = parse_background(r.at("background"), false);

  // options of the static nonlinear solves
  if (r.has("solver")) parse_solver(r.at("solver"), d);

  // benchmarks
  if (r.has("benchmarks")) {
    Node bs = r.at("benchmarks");
    for (size_t i = 0; i < bs.j.size(); ++i) {
      Node n = bs.at(i);
      if (n.j.is_string()) {
        d.benchmarks.push_back(builtin_benchmark(n.str()));
      } else {
        n.only({"name", "Q", "T", "eta_A"});
        Benchmark b;
        b.name = n.req_str("name");
        b.Q = n.req_num("Q");
        b.T = n.req_num("T");
        b.eta_A = n.req_num("eta_A");
        if (!(b.Q > 0 && b.T > 0 && b.eta_A > 0)) throw Error("Q, T and eta_A must be positive", n.path);
        d.benchmarks.push_back(b);
      }
    }
  } else {
    d.benchmarks = {builtin_benchmark("optimistic"), builtin_benchmark("conservative")};
  }

  // scan
  if (r.has("scan")) {
    Node n = r.at("scan");
    n.only({"f_min", "f_max", "live_time", "model", "E_over_N", "C_QCD", "rho_DM", "Q_axion", "Theta95", "ma_fa"});
    auto& s = d.scan;
    s.f_min = n.num("f_min", s.f_min);
    s.f_max = n.num("f_max", s.f_max);
    s.live_time = n.num("live_time", s.live_time);
    s.model = n.str("model", s.model);
    if (s.model == "DFSZ") s.E_over_N = 8.0 / 3.0;
    else if (s.model == "KSVZ") s.E_over_N = 0.0;
    else if (s.model != "custom") throw Error("scan model must be DFSZ, KSVZ or custom", n.path + "/model");
    s.E_over_N = n.num("E_over_N", s.E_over_N);
    s.C_QCD = n.num("C_QCD", s.C_QCD);
    s.rho_DM = n.num("rho_DM", s.rho_DM);
    s.Q_axion = n.num("Q_axion", s.Q_axion);
    s.Theta95 = n.num("Theta95", s.Theta95);
    s.ma_fa = n.num("ma_fa", s.ma_fa);
    if (!(s.f_max > s.f_min && s.f_min > 0)) throw Error("need 0 < f_min < f_max", n.path);
    if (!(s.live_time > 0)) throw Error("live_time must be positive (years)", n.path + "/live_time");
  }
  // full-wave analysis
  if (r.has("fullwave")) {
    Node n = r.at("fullwave");
    if (isxs)
      n.only({"modes", "families", "target_f_Hz", "boundary", "notes"});
    n.only({"frequencies", "f_min", "f_max", "points", "boundary", "modes", "families", "dtn_modes", "scene_frequency",
            "ports", "source", "source_check", "source_quadrature_order", "validation_shunt_R_ohm", "notes",
            "rf_only", "validation_loads", "field_export_directory", "field_currents", "field_probes", "source_controls",
            "source_regions", "target_f_Hz", "eigensolver", "pml", "thickness_m", "adaptive",
            "surface_quadrature_file", "surface_quadrature_order"});
    auto& f = d.fullwave;
    f.enabled = true;
    f.rf_only = n.boolean("rf_only", false);
    f.field_export_directory = n.str("field_export_directory", "");
    f.surface_quadrature_file = n.str("surface_quadrature_file", "");
    f.surface_quadrature_order = static_cast<int>(n.num("surface_quadrature_order", 2));
    if (!is3d && (n.has("surface_quadrature_file") || n.has("surface_quadrature_order")))
      throw Error("surface_quadrature_file is for 3D full-wave designs (\"symmetry\": \"3d\"); the axisymmetric "
                  "engine has no conductor-surface export", n.path + "/surface_quadrature_file");
    if (is3d && !f.surface_quadrature_file.empty() && !f.rf_only)
      throw Error("surface_quadrature_file needs fullwave.rf_only: only then can conductors be PEC boundary faces "
                  "(mesh.remove_pec or an imported mesh); in other 3D designs they are volume elements and nothing "
                  "would be exported", n.path + "/surface_quadrature_file");
    if (f.surface_quadrature_order < 0 || f.surface_quadrature_order > 20)
      throw Error("surface_quadrature_order must be between 0 and 20", n.path + "/surface_quadrature_order");
    if (n.has("field_currents")) f.field_currents = n.at("field_currents").j;
    if (n.has("field_probes")) {
      Node ps=n.at("field_probes");
      if(!ps.j.is_array()) throw Error("field_probes must be an array of [x,y,z]",ps.path);
      for(size_t i=0;i<ps.j.size();++i) f.field_probes.push_back(vec3(ps.at(i)));
    }
    if (n.has("frequencies")) {
      if (n.has("f_min") || n.has("f_max") || n.has("points"))
        throw Error("give either 'frequencies' or 'f_min'/'f_max'/'points', not both", n.path);
      Node fl = n.at("frequencies");
      if (!fl.j.is_array()) throw Error("expected a list of frequencies in Hz", fl.path);
      for (size_t i = 0; i < fl.j.size(); ++i) f.frequencies.push_back(fl.at(i).num());
    } else if (n.has("f_min") || n.has("f_max")) {
      const double a = n.req_num("f_min"), b = n.req_num("f_max");
      const int np = static_cast<int>(n.num("points", 20.0));
      if (!(a > 0 && b >= a)) throw Error("need 0 < f_min <= f_max", n.path);
      if (np < 1 || np > 2000) throw Error("points must be between 1 and 2000", n.path + "/points");
      for (int i = 0; i < np; ++i) f.frequencies.push_back(np == 1 ? a : a * std::pow(b / a, double(i) / (np - 1)));
    }
    if (n.has("adaptive")) parse_adaptive_sweep(n, f, is3d);
    for (double x : f.frequencies)
      if (!(x > 0)) throw Error("full-wave frequencies must be positive (Hz)", n.path + "/frequencies");
    f.boundary = n.str("boundary", f.boundary);
    if (f.boundary != "radiation" && f.boundary != "pec")
      throw Error("fullwave.boundary must be \"radiation\" or \"pec\"", n.path + "/boundary");
    f.modes = static_cast<int>(n.num("modes", 0.0));
    if (f.modes < 0 || f.modes > 200) throw Error("modes must be between 0 and 200", n.path + "/modes");
    if (n.has("families")) {
      Node fa = n.at("families");
      if (!fa.j.is_array()) throw Error("expected a list such as [\"TE\", \"TM\"]", fa.path);
      for (size_t i = 0; i < fa.j.size(); ++i) {
        std::string x = fa.at(i).str();
        if (x != "TE" && x != "TM")
          throw Error(isxs ? "families are \"TM\" (E along z) or \"TE\" (H along z)"
                           : "families are \"TE\" (azimuthal E) or \"TM\" (azimuthal H)", fa.at(i).path);
        f.families.push_back(x);
      }
    }
    if (isxs && f.boundary != "pec" && n.has("boundary"))
      throw Error("a cross-section cavity is closed by its conducting wall: fullwave.boundary must be \"pec\" (or absent)",
                  n.path + "/boundary");
    if (isxs && f.modes == 0) throw Error("a cross-section design needs fullwave.modes > 0", n.path + "/modes");
    if (isxs && f.families.empty()) f.families = {"TM"};  // TM_z: the modes that couple to an axial B0
    f.dtn_modes = static_cast<int>(n.num("dtn_modes", 80.0));
    if (f.dtn_modes < 4 || f.dtn_modes > 400) throw Error("dtn_modes must be between 4 and 400", n.path + "/dtn_modes");
    if (f.frequencies.empty() && f.modes == 0)
      throw Error("fullwave needs frequencies (or f_min/f_max) and/or modes > 0", n.path);
    if (n.has("target_f_Hz")) {
      f.target_f_Hz = n.at("target_f_Hz").num();
      if (!(std::isfinite(f.target_f_Hz) && f.target_f_Hz > 0))
        throw Error("target_f_Hz must be a positive frequency in Hz", n.path + "/target_f_Hz");
      if (f.modes == 0)
        throw Error("target_f_Hz selects eigenmodes: set fullwave.modes > 0 as well", n.path + "/target_f_Hz");
    }
    if (n.has("eigensolver")) parse_eigensolver_3d(n.at("eigensolver"), f, is3d);
    // a prescribed source replaces the static field of a 3D sweep altogether, so it cannot come with a background
    if (is3d && r.has("background") && !f.frequencies.empty() && n.has("source"))
      throw Error("a 3D full-wave sweep cannot combine an imposed background with a prescribed fullwave.source",
                  n.path + "/source",
                  "Give the static field once: as `background` (the solver adds the reaction of superconductors and "
                  "magnetic materials) or as fullwave.source (the applied field alone).");
    if (is3d && r.has("background") && !f.frequencies.empty() && f.rf_only)
      throw Error("fullwave.rf_only skips the static solve, so a 3D sweep would see the background without the "
                  "reaction of its superconductors and magnetic materials", "/background",
                  "Drop rf_only to couple the background with its reaction field, or give the applied field as "
                  "fullwave.source.");
    f.scene_frequency = n.num("scene_frequency", 0.0);
    if (f.scene_frequency < 0) throw Error("scene_frequency must be positive (Hz)", n.path + "/scene_frequency");
    if (n.has("ports")) {
      Node ps = n.at("ports");
      if (!is3d || !d.pickup || d.pickup->kind != Pickup::Kind::Port)
        throw Error("fullwave.ports needs a 3D design with a primary port pickup", ps.path);
      if (!ps.j.is_array()) throw Error("expected an array of additional current ports", ps.path);
      if (!d.pickup->port_boundary.empty())
        throw Error("fullwave.ports with a surface (port_boundary) pickup is not implemented", ps.path);
      std::set<std::string> names{"pickup"}, regions{d.pickup->port};
      for (size_t i = 0; i < ps.j.size(); ++i) {
        Node p = ps.at(i);
        p.only({"name", "region", "toward", "notes"});
        FullWaveSpec::Port q;
        q.name = p.req_str("name");
        q.region = p.req_str("region");
        if (q.name.empty() || !names.insert(q.name).second)
          throw Error("port names must be nonempty and unique ('pickup' is reserved)", p.path + "/name");
        if (!d.find_region(q.region) || !regions.insert(q.region).second)
          throw Error("each port must use a distinct existing region", p.path + "/region");
        const auto mk = d.material_of_region(q.region).kind;
        if (mk == MaterialKind::Superconductor || mk == MaterialKind::Conductor)
          throw Error("the current-port gap must be an RF field region, not a PEC conductor", p.path + "/region");
        if (!p.has("toward")) throw Error("additional ports need an explicit nonzero toward direction", p.path);
        q.toward = vec3(p.at("toward"));
        if (!(q.toward.x*q.toward.x + q.toward.y*q.toward.y + q.toward.z*q.toward.z > 0))
          throw Error("toward must be nonzero so circuit voltage/current signs are explicit", p.path + "/toward");
        f.ports.push_back(q);
      }
    }
    const bool imported2d = !is3d && !isxs && r.has("mesh") && doc.at("mesh").contains("file");
    if (n.has("pml")) {
      Node pl = n.at("pml");
      if (!pl.j.is_array() || pl.j.empty()) throw Error("fullwave.pml must be a nonempty list of layers", pl.path);
      if (!is3d && !imported2d)
        throw Error("fullwave.pml needs a 3D design or a 2D design on an imported mesh", pl.path);
      if (f.boundary != "pec")
        throw Error("fullwave.pml needs fullwave.boundary \"pec\" (the layers terminate a closed domain)", pl.path);
      for (size_t i = 0; i < pl.j.size(); ++i) {
        Node e = pl.at(i);
        e.only({"regions", "type", "center", "axis", "scaling_factor", "curvature", "wavelength_m", "notes"});
        if (!e.has("regions") || !e.at("regions").j.is_array() || e.at("regions").j.empty())
          throw Error("each PML layer needs a nonempty 'regions' list", e.path + "/regions");
        for (size_t k = 0; k < e.at("regions").j.size(); ++k) {
          const std::string rn = e.at("regions").at(k).str();
          if (!d.find_region(rn)) throw Error("PML region '" + rn + "' is not a region", e.at("regions").at(k).path);
        }
        json lj = e.j;
        for (const char* key : {"scaling_factor", "curvature", "wavelength_m"})
          if (e.has(key)) lj[key] = e.at(key).num();
        (void)pml::from_json(lj, is3d ? 3 : (d.symmetry == "planar" ? 2 : 1), e.path);
        f.pml.push_back(lj);
      }
    }
    if (n.has("thickness_m")) {
      if (d.symmetry != "planar") throw Error("fullwave.thickness_m is for planar 2D designs", n.path + "/thickness_m");
      f.thickness_m = n.at("thickness_m").num();
      if (!(std::isfinite(f.thickness_m) && f.thickness_m > 0))
        throw Error("thickness_m must be positive (m)", n.path + "/thickness_m");
    }
    if (n.has("source")) {
      if (!is3d && !imported2d)
        throw Error("prescribed fullwave.source is supported only for 3D full-wave models and 2D designs on an "
                    "imported mesh", n.path + "/source");
      f.source = n.at("source").j;
      const auto parsed = PrescribedMagneticSource::from_json(f.source);
      // radiation: the overlap outside R1 uses the exterior multipoles of B0, which exist only for a compact,
      // current-conserving source (checked against R1 at solve time); a uniform field does not decay
      if (f.boundary == "radiation" && parsed.is_uniform())
        throw Error("a uniform prescribed source has no exterior multipole expansion and cannot be used with "
                    "fullwave.boundary = \"radiation\"", n.path + "/source",
                    "Use closed current segments inside the domain sphere, or boundary \"pec\".");
      if (f.boundary == "radiation") {
        const double extent = parsed.max_distance_m({0., 0., 0.});
        const double imbalance = parsed.max_relative_node_imbalance(1e-9 * std::max(extent, 1e-300));
        if (imbalance > 1e-6)
          throw Error("prescribed source segments do not form closed circuits (relative node current imbalance " +
                      std::to_string(imbalance) + "); with fullwave.boundary = \"radiation\" the field outside the "
                      "domain sphere must be curl-free", n.path + "/source",
                      "Close every filament: endpoints must coincide to 1e-9 of the source extent (write coordinates "
                      "at full precision) with balanced currents.");
      }
    }
    if (n.has("source_controls")) {
      Node controls = n.at("source_controls");
      if (!is3d || f.boundary != "pec" || f.frequencies.empty() || !controls.j.is_array())
        throw Error("source_controls needs an array in a 3D PEC frequency sweep (with a radiation boundary the "
                    "controls would also need their own exterior overlap, which is not implemented)", controls.path);
      std::set<std::string> names;
      for (size_t i = 0; i < controls.j.size(); ++i) {
        Node item = controls.at(i);
        item.only({"name","source","quadrature_order"});
        const std::string name = item.req_str("name");
        if (name.empty() || !names.insert(name).second)
          throw Error("source-control names must be nonempty and unique",item.path+"/name");
        const json source = item.at("source").j;
        (void)PrescribedMagneticSource::from_json(source);
        const double order = item.num("quadrature_order",0.0);
        if (!(std::isfinite(order) && order >= 0 && order <= 30 && std::floor(order) == order))
          throw Error("source-control quadrature_order must be an integer between 0 and 30",item.path+"/quadrature_order");
        f.source_controls.push_back({{"name",name},{"source",source},{"quadrature_order",static_cast<int>(order)}});
      }
    }
    if (n.has("source_regions")) {
      Node sr = n.at("source_regions");
      if (f.boundary != "pec")
        throw Error("source_regions needs fullwave.boundary \"pec\" (the exterior term of a radiation boundary uses the "
                    "unrestricted source)", sr.path);
      if (!n.has("source") || !sr.j.is_array() || sr.j.empty())
        throw Error("source_regions needs fullwave.source and a nonempty list of region names", sr.path,
                    "B0 is set to zero outside the listed regions (a COMSOL External Current Density on some domains).");
      for (size_t i = 0; i < sr.j.size(); ++i) {
        const std::string name = sr.at(i).str();
        if (!d.find_region(name)) throw Error("source region '" + name + "' is not a region", sr.at(i).path);
        f.source_regions.push_back(name);
      }
    }
    f.source_check = n.boolean("source_check", false);
    const double qorder = n.num("source_quadrature_order", 0.0);
    if (!(std::isfinite(qorder) && qorder >= 0 && qorder <= 30 && std::floor(qorder) == qorder))
      throw Error("source_quadrature_order must be an integer between 0 and 30", n.path + "/source_quadrature_order");
    f.source_quadrature_order = static_cast<int>(qorder);
    if (f.source_check && (!is3d || f.boundary != "pec" || f.frequencies.empty()))
      throw Error("source_check needs a 3D PEC frequency sweep (with a radiation boundary the exterior part of the "
                  "source has no finite-element right-hand side)", n.path + "/source_check");
    if (n.has("validation_shunt_R_ohm")) {
      Node rs = n.at("validation_shunt_R_ohm");
      if (!is3d || f.boundary != "pec" || f.frequencies.empty() || !rs.j.is_array() || rs.j.size() != f.ports.size() + 1)
        throw Error("validation_shunt_R_ohm needs one positive resistor per port in a 3D PEC sweep", rs.path);
      for (size_t i = 0; i < rs.j.size(); ++i) {
        const double R = rs.at(i).num();
        if (!(std::isfinite(R) && R > 0)) throw Error("shunt resistances must be finite and positive", rs.at(i).path);
        f.validation_shunt_R_ohm.push_back(R);
      }
    }
    if (n.has("validation_loads")) {
      Node ls = n.at("validation_loads");
      if (!is3d || f.boundary != "pec" || f.frequencies.empty() || !ls.j.is_array() || ls.j.size() != f.ports.size()+1 ||
          !f.validation_shunt_R_ohm.empty())
        throw Error("validation_loads needs one series R/L/C object per 3D PEC port, without legacy shunts", ls.path);
      f.validation_loads = json::array();
      for (size_t i=0; i<ls.j.size(); ++i) {
        Node l=ls.at(i); l.only({"R_ohm","L_H","C_F"}); json v;
        for (const char* key : {"R_ohm","L_H","C_F"}) {
          const double x=l.num(key,0.0);
          if (!std::isfinite(x) || x<0) throw Error("load values must be finite and nonnegative",l.path);
          v[key]=x;
        }
        f.validation_loads.push_back(v);
      }
    }
    // modes-only RF designs (3D cavities) need no port: the closed PEC structure alone defines the eigenproblem
    const bool modes_only = f.frequencies.empty() && f.modes > 0 && !d.pickup;
    if (f.rf_only && imported2d) {
      if (f.boundary != "pec" || !d.windings.empty() || d.electrostatics.enabled ||
          (!f.frequencies.empty() && (!d.pickup || d.pickup->kind != Pickup::Kind::Port || d.pickup->port_boundary.empty())))
        throw Error("a 2D design on an imported mesh (rf_only) needs boundary \"pec\", no windings/electrostatics, and "
                    "for a frequency sweep a port pickup on a boundary (pickup.port_boundary)", n.path);
    } else if (f.rf_only && (!is3d || f.boundary!="pec" || (!modes_only && (!d.pickup || d.pickup->kind!=Pickup::Kind::Port)) ||
                      !d.windings.empty() || d.electrostatics.enabled))
      throw Error("rf_only requires a 3D PEC model (boundary \"pec\") with a port pickup, or without a pickup and "
                  "with eigenmodes only (modes > 0, no frequencies), and without static windings/electrostatics", n.path);
    if (!f.field_currents.is_null()) {
      Node cs=n.at("field_currents");cs.only({"re","im"});
      for(const char* key:{"re","im"}) {
        Node vs=cs.at(key);
        if(!vs.j.is_array() || vs.j.size()!=f.ports.size()+1)
          throw Error("field_currents needs re and im arrays with one finite value per port",vs.path);
        for(size_t i=0;i<vs.j.size();++i) {
          const double v=vs.at(i).num();
          if(!std::isfinite(v)) throw Error("field current must be finite",vs.at(i).path);
          f.field_currents[key][i]=v;
        }
      }
    }
  }
  // cavity haloscope analysis of the eigenmodes (beta)
  if (r.has("cavity") && is3d) {
    parse_cavity_3d(r.at("cavity"), d);
  } else if (r.has("cavity")) {
    Node n = r.at("cavity");
    auto& c = d.cavity;
    if (isxs) {
      // z-uniform cross-section: the domain boundary is a conducting wall (`wall_material`), conductor
      // regions and curves are PEC posts/partitions; optional end caps at distance `length`
      n.only({"interior_point", "losses", "wall_material", "length", "end_cap_material", "allow_lossless_walls",
              "notes"});
      c.enabled = true;
      c.allow_lossless_walls = n.boolean("allow_lossless_walls", false);
      if (n.has("interior_point")) {
        c.interior_point = n.at("interior_point").vec2();
        c.interior_given = true;
      }
      c.losses = n.boolean("losses", true);
      auto conductor_material = [&](const std::string& key) {
        const std::string nm = n.req_str(key);
        known_material(nm, n.path + "/" + key);
        const auto k = d.materials.at(nm).kind;
        if (k != MaterialKind::Conductor && k != MaterialKind::Superconductor)
          throw Error(strcat("cavity.", key, " '", nm, "' must be a conductor or superconductor material"),
                      n.path + "/" + key, "Use e.g. \"copper\" or a material of kind \"conductor\" with an rf model.");
        return nm;
      };
      if (n.has("wall_material")) c.wall_material = conductor_material("wall_material");
      if (n.has("length")) {
        c.length = n.at("length").num();
        if (!(std::isfinite(c.length) && c.length > 0))
          throw Error("cavity.length must be a positive length in metres (the distance between the end caps)",
                      n.path + "/length");
      }
      if (n.has("end_cap_material")) {
        if (!(c.length > 0))
          throw Error("end_cap_material needs cavity.length (the end caps are at z = 0 and z = length)",
                      n.path + "/end_cap_material");
        c.end_cap_material = conductor_material("end_cap_material");
      } else {
        c.end_cap_material = c.wall_material;
      }
      // as in 3D: a named wall material without rf data would make that wall silently lossless
      for (const std::string* key : {&c.wall_material, &c.end_cap_material}) {
        if (key->empty() || !c.losses || c.allow_lossless_walls || !d.materials.at(*key).rf.model.empty()) continue;
        const std::string fld = key == &c.wall_material ? "wall_material" : "end_cap_material";
        throw Error("cavity." + fld + " '" + *key + "' has no rf data: the wall would be lossless and Q0 would leave "
                    "out its loss", n.path + "/" + fld,
                    "Give the material an \"rf\" block (e.g. the builtin \"copper\"), or set \"cavity\": "
                    "{\"allow_lossless_walls\": true} if lossless walls are intended.");
      }
      if (d.background.type == "grid")
        throw Error("a cross-section design takes only a uniform axial background (it sets |B0| for "
                    "magnetoresistance and flux-flow wall losses; C does not depend on it)", "/background");
    } else {
      n.only({"interior_point", "form_factor", "losses", "allow_lossless_walls", "notes"});
      c.enabled = true;
      c.allow_lossless_walls = n.boolean("allow_lossless_walls", false);
      if (!d.fullwave.enabled || d.fullwave.modes == 0)
        throw Error("the cavity analysis post-processes eigenmodes: it needs fullwave.modes > 0", n.path,
                    "Add \"fullwave\": {\"modes\": 6, \"boundary\": \"pec\"}.");
      if (!d.fullwave.frequencies.empty())
        throw Error("a cavity design cannot have a full-wave frequency sweep yet (the sweep would be restricted to the "
                    "cavity as well)", "/fullwave/frequencies", "Remove the frequencies, or run the sweep in a separate design "
                    "without the cavity section.");
      if (!n.has("interior_point"))
        throw Error("missing required field 'interior_point' (a point [r, z] inside the cavity)", n.path);
      c.interior_point = n.at("interior_point").vec2();
      if (!(c.interior_point.r >= 0)) throw Error("interior_point needs r >= 0", n.path + "/interior_point");
      if (n.has("form_factor")) {
        Node ff = n.at("form_factor");
        ff.only({"B_ref_point", "B0", "notes"});
        if (ff.has("B_ref_point")) {
          c.B_ref_point = ff.at("B_ref_point").vec2();
          if (!(c.B_ref_point->r >= 0)) throw Error("B_ref_point needs r >= 0", ff.path + "/B_ref_point");
        }
        if (ff.has("B0")) {
          c.B0_field = ff.at("B0").str();
          if (c.B0_field != "applied" && c.B0_field != "static")
            throw Error(strcat("unknown form_factor.B0 '", c.B0_field, "'"), ff.path + "/B0",
                        "Use \"applied\" (magnet field, superconducting cavity walls transparent; default) or \"static\" "
                        "(full static solution: closed superconducting walls expel B0).");
        }
      }
      c.losses = n.boolean("losses", true);
      c.interior_given = true;
    }
  }
  // critical-state (screening-current) analysis
  if (r.has("hts")) {
    Node n = r.at("hts");
    n.only({"regions", "drive", "waveform", "steps_per_segment", "field_of_view", "newton_tol", "max_newton",
            "e_floor", "profile_points", "notes"});
    auto& h = d.hts;
    h.enabled = true;
    if (is3d) throw Error("the critical-state model is axisymmetric", n.path,
                          "Solve the HTS screening currents on the axisymmetric design.");
    Node rs = n.at("regions");
    if (!rs.j.is_array() || rs.j.empty()) throw Error("hts.regions must list at least one region", rs.path);
    for (size_t i = 0; i < rs.j.size(); ++i) {
      Node x = rs.at(i);
      HTSRegion g;
      if (x.j.is_string()) {
        g.region = x.str();
      } else {
        x.only({"region", "conductor", "initial", "notes"});
        g.region = x.req_str("region");
        g.conductor = x.str("conductor", "");
        g.initial = x.str("initial", g.initial);
      }
      if (g.conductor.empty()) g.conductor = "rebco";
      known_conductor(g.conductor, x.path + "/conductor");
      if (!d.find_region(g.region)) {
        const bool off = std::count(d.disabled_regions.begin(), d.disabled_regions.end(), g.region) > 0;
        throw Error("hts region '" + g.region + "' is " + (off ? "disabled" : "not a region"), x.path + "/region",
                    "Critical-state regions are bulk/homogenized-stack regions with a superconductor material.");
      }
      if (d.material_of_region(g.region).kind != MaterialKind::Superconductor) {
        throw Error("hts region '" + g.region + "' is not made of a superconductor", x.path + "/region",
                    "Give it material \"superconductor\" (or \"nb\"): the static and pickup solves keep the ideal "
                    "(Meissner) model, the critical-state analysis replaces it by the power law.");
      }
      if (g.initial != "zero_field_cooled" && g.initial != "field_cooled")
        throw Error("hts initial state must be \"zero_field_cooled\" or \"field_cooled\"", x.path + "/initial",
                    "zero_field_cooled: cooled in zero field, then the drive ramps up (the region screens). "
                    "field_cooled: cooled with the drive already at scale(t_0) and no screening currents.");
      for (auto& other : h.regions)
        if (other.region == g.region) throw Error("region '" + g.region + "' is listed twice", x.path + "/region");
      h.regions.push_back(g);
    }
    h.steps_per_segment = static_cast<int>(n.num("steps_per_segment", 20.0));
    if (h.steps_per_segment < 1 || h.steps_per_segment > 100000)
      throw Error("steps_per_segment must be between 1 and 100000", n.path + "/steps_per_segment");
    if (n.has("waveform") && n.has("drive"))
      throw Error("give either 'drive' (ramp/hold/cycles) or 'waveform' (times and scales), not both", n.path);
    if (n.has("waveform")) {
      Node w = n.at("waveform");
      w.only({"times", "scales"});
      Node ts = w.at("times"), ss = w.at("scales");
      if (!ts.j.is_array() || !ss.j.is_array() || ts.j.size() != ss.j.size() || ts.j.size() < 2)
        throw Error("waveform needs 'times' [s] and 'scales' of equal length >= 2", w.path);
      for (size_t i = 0; i < ts.j.size(); ++i) {
        h.times.push_back(ts.at(i).num());
        h.scales.push_back(ss.at(i).num());
        if (i > 0 && !(h.times[i] > h.times[i - 1])) throw Error("waveform times must increase", ts.path);
      }
    } else {
      Node w = n.has("drive") ? n.at("drive") : n;
      if (n.has("drive")) w.only({"t_ramp", "t_hold", "ramp_down", "t_hold_end", "scale", "cycles"});
      const double tr = w.num("t_ramp", 1.0), th = w.num("t_hold", 0.0), te = w.num("t_hold_end", 0.0);
      const double s1 = w.num("scale", 1.0);
      const bool down = w.boolean("ramp_down", true);
      const int cycles = static_cast<int>(w.num("cycles", 1.0));
      if (!(tr > 0)) throw Error("t_ramp must be positive (s)", w.path + "/t_ramp");
      if (th < 0 || te < 0) throw Error("hold times must be >= 0 (s)", w.path);
      if (cycles < 1 || cycles > 1000) throw Error("cycles must be between 1 and 1000", w.path + "/cycles");
      double t = 0;
      h.times.push_back(0.0);
      h.scales.push_back(0.0);
      for (int k = 0; k < cycles; ++k) {
        t += tr; h.times.push_back(t); h.scales.push_back(s1);
        if (th > 0) { t += th; h.times.push_back(t); h.scales.push_back(s1); }
        if (!down) break;
        t += tr; h.times.push_back(t); h.scales.push_back(0.0);
        if (te > 0) { t += te; h.times.push_back(t); h.scales.push_back(0.0); }
      }
    }
    if (n.has("field_of_view")) {
      Node f = n.at("field_of_view");
      if (!f.j.is_array() || f.j.empty()) throw Error("field_of_view must list points [[r, z], ...]", f.path);
      for (size_t i = 0; i < f.j.size(); ++i) {
        h.field_of_view.push_back(f.at(i).vec2());
        check_nonneg_r(h.field_of_view.back().r, f.at(i).path);
      }
    }
    h.newton_tol = n.num("newton_tol", h.newton_tol);
    h.max_newton = static_cast<int>(n.num("max_newton", h.max_newton));
    h.e_floor = n.num("e_floor", h.e_floor);
    h.profile_points = static_cast<int>(n.num("profile_points", h.profile_points));
    if (!(h.newton_tol > 0 && h.newton_tol < 1)) throw Error("newton_tol must be in (0, 1)", n.path + "/newton_tol");
    if (h.max_newton < 1 || h.max_newton > 1000) throw Error("max_newton must be between 1 and 1000", n.path + "/max_newton");
    if (!(h.e_floor > 0 && h.e_floor < 1)) throw Error("e_floor must be in (0, 1)", n.path + "/e_floor");
    if (h.profile_points < 0 || h.profile_points > 10000)
      throw Error("profile_points must be between 0 and 10000", n.path + "/profile_points");
  }
  // electrostatics (capacitance matrices, parasitic and neck capacitance, self-resonance)
  if (r.has("electrostatics")) {
    Node n = r.at("electrostatics");
    n.only({"boundary", "notes"});
    auto& f = d.electrostatics;
    f.enabled = true;
    f.boundary = n.str("boundary", f.boundary);
    if (f.boundary != "open" && f.boundary != "grounded") {
      throw Error("electrostatics.boundary must be \"open\" or \"grounded\"", n.path + "/boundary",
                  "\"open\": the exact Laplace exterior map (ground at infinity); \"grounded\": phi = 0 on the "
                  "outer sphere at mesh.domain_radius.");
    }
    f.notes = n.str("notes", "");
  }
  // ---------------------------------------------------------------------------------------------
  // cost
  if (r.has("cost")) {
    Node n = r.at("cost");
    n.only({"model", "a", "kappa", "p_energy", "p_area", "iron_cost_per_kg", "cold_envelope", "B_peak_cap",
            "sc_wall_cap", "load_line_cap"});
    auto& c = d.cost;
    c.model = n.str("model", c.model);
    c.a = n.num("a", c.a);
    c.kappa = n.num("kappa", c.kappa);
    c.p_energy = n.num("p_energy", c.p_energy);
    c.p_area = n.num("p_area", c.p_area);
    c.iron_cost_per_kg = n.num("iron_cost_per_kg", c.iron_cost_per_kg);
    c.cold_envelope = n.str("cold_envelope", c.cold_envelope);
    if (c.cold_envelope != "bounding_cylinder") {
      throw Error("unknown cost.cold_envelope '" + c.cold_envelope + "'", n.path + "/cold_envelope",
                  "Only \"bounding_cylinder\" (A_cold = 2 pi R (R + H) of the cold parts) is implemented.");
    }
    c.B_peak_cap = n.num("B_peak_cap", 0.0);
    c.sc_wall_cap = n.num("sc_wall_cap", 0.0);
    c.load_line_cap = n.num("load_line_cap", 0.0);
    if (c.load_line_cap < 0) throw Error("load_line_cap must be >= 0 (fraction of Jc)", n.path + "/load_line_cap");
  }
  // ---- mechanics and thermal analyses ----
  if (r.has("mechanics")) {
    Node n = r.at("mechanics");
    n.only({"supports", "pressures", "cooldown", "magnetic_stress_form", "symmetry_planes", "probes", "external_field",
            "notes"});
    auto& mm = d.mechanics;
    mm.enabled = true;
    mm.magnetic_stress_form = n.str("magnetic_stress_form", "dipole");
    if (mm.magnetic_stress_form != "dipole" && mm.magnetic_stress_form != "minkowski")
      throw Error("mechanics.magnetic_stress_form must be \"dipole\" or \"minkowski\"", n.path + "/magnetic_stress_form",
                  "\"dipole\" (the default): the interior magnetic stress sym(H B^T) - mu0 |H|^2/2 I; \"minkowski\": "
                  "sym(H B^T) - (H . B - w) I (docs/physics/forces.md, \"Magnetic loads for the mechanics\").");
    if (d.fullwave.rf_only) throw Error("mechanics needs the static solve, which fullwave.rf_only skips", n.path);
    for (const char* k : {"symmetry_planes", "probes", "external_field"})
      if (n.has(k) && d.symmetry != "3d") throw Error(std::string("mechanics.") + k + " is for 3D designs", n.path + "/" + k);
    mm.cooldown = n.boolean("cooldown", false);
    if (n.has("supports")) {
      Node ss = n.at("supports");
      if (!ss.j.is_array()) throw Error("supports must be a list", ss.path);
      for (size_t i = 0; i < ss.j.size(); ++i) {
        Node q = ss.at(i);
        q.only({"region", "fix", "notes"});
        Support sup;
        sup.region = q.req_str("region");
        sup.fix = q.str("fix", "all");
        const bool fix3 = d.symmetry == "3d";  // 3D fixes Cartesian components
        if (sup.fix != "all" && sup.fix != (fix3 ? "x" : "r") && sup.fix != "z" && !(fix3 && sup.fix == "y")) {
          throw Error(fix3 ? "support 'fix' must be \"all\", \"x\", \"y\" or \"z\" in a 3D design"
                           : "support 'fix' must be \"all\", \"r\" or \"z\"", q.path + "/fix",
                      fix3 ? "A component fixes that Cartesian displacement; inclined constraints: mechanics.symmetry_planes."
                           : "\"r\" fixes the radial displacement only, \"z\" the axial one, \"all\" both.");
        }
        if (!d.find_region(sup.region)) {
          const bool off = std::count(d.disabled_regions.begin(), d.disabled_regions.end(), sup.region) > 0;
          throw Error("support refers to " + std::string(off ? "disabled" : "unknown") + " region '" + sup.region + "'",
                      q.path + "/region");
        }
        mm.supports.push_back(sup);
      }
    }
    if (n.has("pressures")) {
      Node ps = n.at("pressures");
      if (!ps.j.is_array()) throw Error("pressures must be a list", ps.path);
      for (size_t i = 0; i < ps.j.size(); ++i) {
        Node q = ps.at(i);
        q.only({"on", "from", "p_Pa", "notes"});
        PressureLoad pl;
        pl.on = q.req_str("on");
        pl.from = q.str("from", "vacuum");
        pl.p_Pa = q.req_num("p_Pa");
        if (!d.find_region(pl.on)) throw Error("pressure load 'on' is not a region: '" + pl.on + "'", q.path + "/on");
        if (pl.from != "vacuum" && !d.find_region(pl.from)) {
          throw Error("pressure load 'from' is neither a region nor \"vacuum\": '" + pl.from + "'", q.path + "/from",
                      "\"vacuum\" means every face of 'on' that borders a non-structural element (air, a gap, a port).");
        }
        if (pl.on == pl.from) throw Error("a pressure load needs two different sides", q.path);
        mm.pressures.push_back(pl);
      }
    }
    // A structural region that is magnetic and carries current: the divergence of the interior magnetic stress already
    // contains the force on the current (mu0 J x H), so the Lorentz load and the magnetic loads would count it twice.
    for (const Winding& w : d.windings) {
      const Material& mt = d.material_of_region(w.region);
      const bool magnetic = mt.kind == MaterialKind::Iron || (mt.kind == MaterialKind::Linear && mt.mu_r != 1.0);
      if (!magnetic || !mt.mech.given) continue;
      throw Error(strcat("the winding region '", w.region, "' is magnetic (material '",
                         mt.name, "', mu_r ", mt.mu_r,
                         ") and part of the structure: the mechanics cannot load a region that is magnetic and carries "
                         "current (its interior magnetic stress already contains the force on the current, which the "
                         "Lorentz load would add again)"),
                  "/mechanics",
                  "Model the winding as a non-magnetic region (mu_r 1) next to the magnetic part, or drop the "
                  "material's \"mechanical\" block so that the winding is not part of the structure.",
                  model::codes::mechanics_magnetic_current_region);
    }
  }
  if (r.has("thermal")) {
    Node n = r.at("thermal");
    n.only({"fixed", "loads", "probes", "notes"});  // probes: 3D only (cpp/src/model3d_mech.cpp)
    auto& tt = d.thermal;
    tt.enabled = true;
    if (n.has("probes") && d.symmetry != "3d") throw Error("thermal.probes is for 3D designs", n.path + "/probes");
    if (d.fullwave.rf_only) throw Error("the thermal analysis does not run with fullwave.rf_only", n.path);
    if (n.has("fixed")) {
      Node fs = n.at("fixed");
      if (!fs.j.is_array()) throw Error("thermal.fixed must be a list", fs.path);
      for (size_t i = 0; i < fs.j.size(); ++i) {
        Node q = fs.at(i);
        q.only({"region", "curve", "T_K", "notes"});
        ThermalFix f;
        f.T_K = q.req_num("T_K");
        if (q.has("region") == q.has("curve"))
          throw Error("give exactly one of 'region' or 'curve'", q.path);
        if (q.has("region")) {
          f.region = q.req_str("region");
          if (!d.find_region(f.region)) throw Error("unknown region '" + f.region + "'", q.path + "/region");
        } else {
          f.curve = q.req_str("curve");
          if (!d.find_curve(f.curve)) throw Error("unknown curve '" + f.curve + "'", q.path + "/curve");
        }
        if (!(f.T_K > 0)) throw Error("T_K must be positive (kelvin)", q.path + "/T_K");
        tt.fixed.push_back(f);
      }
    }
    if (n.has("loads")) {
      Node ls = n.at("loads");
      if (!ls.j.is_array()) throw Error("thermal.loads must be a list", ls.path);
      for (size_t i = 0; i < ls.j.size(); ++i) {
        Node q = ls.at(i);
        q.only({"region", "W", "W_m3", "notes"});
        ThermalLoad l;
        l.region = q.req_str("region");
        if (!d.find_region(l.region)) throw Error("unknown region '" + l.region + "'", q.path + "/region");
        if (q.has("W") == q.has("W_m3"))
          throw Error("give exactly one of 'W' (total power in the region) or 'W_m3' (power density)", q.path);
        if (q.has("W")) {
          l.total = true;
          l.W = q.at("W").num();
        } else {
          l.W_m3 = q.at("W_m3").num();
        }
        tt.loads.push_back(l);
      }
    }
    if (tt.fixed.empty())
      throw Error("the thermal analysis needs at least one prescribed temperature", n.path + "/fixed",
                  "Add {\"region\": NAME, \"T_K\": value} (a heat sink) so the temperature level is set.");
  }
  // ---- end mechanics and thermal analyses ----
  // mesh
  if (r.has("mesh")) {
    Node n = r.at("mesh");
    n.only({"order", "size", "surface_size", "domain_radius", "domain_center_z", "refinements", "adapt",
            "domain_solid", "symmetry", "remove_pec", "file", "info_file", "far_size", "surface_layer",
            "threads", "algorithm3d", "curvature_points", "geometry_order", "extend_from_boundary",
            "optimize_netgen"});
    if (isxs) n.only({"order", "size", "surface_size", "refinements"});
    auto& m = d.mesh;
    for (const char* key : {"far_size","surface_layer","threads","algorithm3d","curvature_points"}) if(n.has(key)) {
      Node v=n.at(key);
      if(!is3d || !v.j.is_number() || !std::isfinite(v.num()) || v.num()<=0)
        throw Error("3D mesher control must be a positive finite numeric literal",v.path);
      if((std::string(key)=="threads" || std::string(key)=="algorithm3d" || std::string(key)=="curvature_points") &&
          std::floor(v.num())!=v.num()) throw Error("mesher count must be an integer",v.path);
    }
    if (n.has("extend_from_boundary")) {  // gmsh Mesh.MeshSizeExtendFromBoundary (3D mesher)
      Node v = n.at("extend_from_boundary");
      if (!is3d || !v.j.is_number() || std::floor(v.num()) != v.num() || v.num() < 0 || v.num() > 2)
        throw Error("mesh.extend_from_boundary is 0, 1 or 2 (gmsh Mesh.MeshSizeExtendFromBoundary), for 3D designs",
                    v.path, "1 grades the volume mesh from the boundary sizes (e.g. curvature-refined walls).");
    }
    if (n.has("optimize_netgen") && (!is3d || !n.at("optimize_netgen").j.is_boolean()))
      throw Error("mesh.optimize_netgen is true or false, for 3D designs", n.path + "/optimize_netgen");
    m.remove_pec=n.boolean("remove_pec",false);
    m.file=n.str("file",""); m.info_file=n.str("info_file","");
    if (m.file.empty()!=m.info_file.empty()) throw Error("mesh.file and mesh.info_file must be supplied together",n.path);
    if (n.has("domain_solid")) m.domain_solid=n.at("domain_solid").j;
    if (n.has("symmetry")) {
      Node ss=n.at("symmetry");
      if (!ss.j.is_array()) throw Error("mesh.symmetry must be an array of named plane cuts",ss.path);
      std::set<std::string> axes,names;
      for (size_t i=0;i<ss.j.size();++i) {
        Node p=ss.at(i); p.only({"name","axis","side","type"});
        const std::string name=p.req_str("name"),axis=p.req_str("axis"),type=p.req_str("type");
        const double side=p.num("side",1);
        if (name.empty() || !names.insert(name).second || !axes.insert(axis).second ||
            (axis!="x" && axis!="y" && axis!="z") || (type!="pec" && type!="pmc") || (side!=1 && side!=-1))
          throw Error("symmetry needs unique name/axis, x|y|z, side +/-1 and type pec|pmc",p.path);
        m.symmetry.push_back({{"name",name},{"axis",axis},{"side",side},{"type",type}});
      }
    }
    if ((m.remove_pec || !m.symmetry.empty() || !m.domain_solid.is_null() || !m.file.empty()) && !d.fullwave.rf_only)
      throw Error("PEC holes, named symmetry, custom domains and mesh import require fullwave.rf_only",n.path);
    m.order = static_cast<int>(n.num("order", m.order));
    m.geometry_order = static_cast<int>(n.num("geometry_order", 0));
    if (n.has("geometry_order") && (!is3d || (m.geometry_order != 1 && m.geometry_order != 2) || m.geometry_order > m.order))
      throw Error("mesh.geometry_order is 1 or 2 and at most mesh.order, for 3D designs", n.path + "/geometry_order",
                  "Element geometry of higher order than the fields breaks the exactness of rigid motions.");
    if (m.order < 1 || m.order > 8) throw Error("mesh order must be between 1 and 8", n.path + "/order");
    m.size = n.num("size", 0.0);
    m.surface_size = n.num("surface_size", 0.0);
    m.domain_radius = n.num("domain_radius", 0.0);
    m.domain_center_z = n.num("domain_center_z", 0.0);
    m.refinements = static_cast<int>(n.num("refinements", 0.0));
    if (n.has("adapt")) {
      Node a = n.at("adapt");
      a.only({"cycles", "tol", "reduction", "max_elements", "watch"});
      m.adapt.cycles = static_cast<int>(a.num("cycles", 4.0));
      if (a.has("watch")) {
        m.adapt.watch_given = true;
        Node w = a.at("watch");
        if (!w.j.is_array() || w.j.empty())
          throw Error("adapt.watch must be a non-empty array of \"Psi\", \"L_p\", \"W_mag\", \"Gamma\"", w.path);
        m.adapt.watch.clear();
        for (size_t i = 0; i < w.j.size(); ++i) {
          const std::string q = w.at(i).str();
          if (q != "Psi" && q != "L_p" && q != "W_mag" && q != "Gamma")
            throw Error("unknown adapt.watch quantity '" + q + "'", w.at(i).path,
                        "Use Psi, L_p, W_mag or Gamma (the pickup surface-loss factors, pickup.losses).");
          m.adapt.watch.push_back(q);
        }
        if (std::find(m.adapt.watch.begin(), m.adapt.watch.end(), "Gamma") != m.adapt.watch.end()) {
          auto conducting = [&](const std::string& name) {
            auto it = d.materials.find(name);
            return it != d.materials.end() && (it->second.kind == MaterialKind::Superconductor ||
                                               it->second.kind == MaterialKind::Conductor);
          };
          bool surfaces = false;
          for (auto& g : d.regions) surfaces = surfaces || conducting(g.material);
          for (auto& c : d.curves) surfaces = surfaces || conducting(c.material);
          if (!d.pickup || !surfaces)
            throw Error("adapt.watch \"Gamma\" needs a pickup and a conductor or superconductor surface", w.path,
                        "Gamma is the pickup's surface-loss factor (pickup.losses); without them there is nothing "
                        "to watch.");
          // Q = 2 pi f L_p / R_eff: watching the loss implies watching L_p
          if (std::find(m.adapt.watch.begin(), m.adapt.watch.end(), "L_p") == m.adapt.watch.end())
            m.adapt.watch.push_back("L_p");
        }
      }
      m.adapt.tol = a.num("tol", m.adapt.tol);
      m.adapt.reduction = a.num("reduction", m.adapt.reduction);
      m.adapt.max_elements = static_cast<long>(a.num("max_elements", static_cast<double>(m.adapt.max_elements)));
      if (m.adapt.cycles < 0 || m.adapt.cycles > 20) throw Error("adapt.cycles must be between 0 and 20", a.path + "/cycles");
      if (!(m.adapt.tol > 0)) throw Error("adapt.tol must be positive", a.path + "/tol");
      if (!(m.adapt.reduction > 0 && m.adapt.reduction < 1))
        throw Error("adapt.reduction must be between 0 and 1", a.path + "/reduction");
      // every cycle meshes anew and would be refined uniformly again, on top of sizes measured on a refined mesh
      if (m.adapt.cycles > 0 && m.refinements > 0)
        throw Error("mesh.refinements cannot be combined with mesh.adapt", n.path + "/refinements",
                    "Each adaptive cycle would refine its new mesh again. Use mesh.adapt alone, or a smaller mesh.size.");
    }
    if (!std::isfinite(m.domain_center_z))
      throw Error("domain_center_z must be a finite number", n.path + "/domain_center_z");
    if (!m.file.empty() && (!m.symmetry.empty() || !m.domain_solid.is_null() || m.adapt.cycles > 0))
      throw Error("an imported mesh (mesh.file) cannot be combined with mesh.symmetry, mesh.domain_solid or mesh.adapt: "
                  "the mesher does not run", n.path);
  }
  // imported regions and surface ports exist only with an imported mesh
  {
    std::function<bool(const Solid&)> imported = [&](const Solid& s) {
      if (s.kind == Solid::Kind::Imported) return true;
      for (const auto& c : s.children) if (imported(c)) return true;
      return false;
    };
    for (size_t i = 0; i < d.regions.size(); ++i)
      if (is3d && imported(d.regions[i].solid) &&
          (d.mesh.file.empty() || d.regions[i].solid.kind != Solid::Kind::Imported))
        throw Error("region '" + d.regions[i].name + "' uses an 'imported' solid, which needs mesh.file and "
                    "cannot be part of a boolean", "/regions",
                    "Imported regions take their elements from mesh.file (attribute 2 + region index).");
    for (size_t i = 0; i < d.regions.size(); ++i)
      if (!is3d && d.regions[i].shape.kind == Shape::Kind::Imported && d.mesh.file.empty())
        throw Error("region '" + d.regions[i].name + "' uses an 'imported' shape, which needs mesh.file and "
                    "mesh.info_file", "/regions", "Imported regions take their elements from mesh.file (attribute 2 + k).");
    if (!is3d && !isxs && !d.mesh.file.empty())
      for (size_t i = 0; i < d.regions.size(); ++i)
        if (d.regions[i].shape.kind != Shape::Kind::Imported)
          throw Error("region '" + d.regions[i].name + "': a 2D design on an imported mesh needs 'imported' shapes "
                      "(the elements come from mesh.file)", "/regions");
    if (d.pickup && !d.pickup->port_boundary.empty() && d.mesh.file.empty())
      throw Error("pickup.port_boundary needs an imported mesh (mesh.file and mesh.info_file)", "/pickup/port_boundary");
  }
  // The critical-state (HTS) analysis does not drive linear magnetic regions by a background yet:
  // the static solve does, so the two would disagree. Refuse the combination.
  if (d.hts.enabled && !d.background.type.empty()) {
    for (size_t i = 0; i < d.regions.size(); ++i) {
      const Material& m = d.materials.at(d.regions[i].material);
      if (m.kind == MaterialKind::Linear && m.mu_r != 1.0)
        throw Error(strcat("region '", d.regions[i].name, "' is a linear magnetic material (mu_r = ", m.mu_r,
                           "), and the critical-state ('hts') analysis does not yet include a background field's "
                           "drive of magnetic regions"),
                    strcat("/regions/", i, "/material"),
                    "Give the background's magnet as windings instead of a 'background', set mu_r = 1, or drop "
                    "the 'hts' section.");
    }
  }
  // Combinations with a region of kind soft_magnetic (a nonlinear magnetic law) that the document alone decides:
  // refused here, so that validate, resolve, mesh and Design(...) refuse them before a solve (the engines keep their
  // checks as backstops); what only the mesh decides stays in the engines (validate lists it as a deferred finding).
  {
    std::vector<std::string> law_regions, magnetic_regions;
    for (const Region& g : d.regions) {
      const Material& m = d.materials.at(g.material);
      const bool law = m.kind == MaterialKind::Iron;
      if (law && std::find(law_regions.begin(), law_regions.end(), g.name) == law_regions.end())
        law_regions.push_back(g.name);
      if ((law || (m.kind == MaterialKind::Linear && m.mu_r != 1.0)) &&
          std::find(magnetic_regions.begin(), magnetic_regions.end(), g.name) == magnetic_regions.end())
        magnetic_regions.push_back(g.name);
    }
    auto quoted = [](const std::vector<std::string>& names) {
      std::string s;
      for (size_t i = 0; i < names.size(); ++i)
        s += (i == 0 ? "" : (i + 1 == names.size() ? " and " : ", ")) + ("'" + names[i] + "'");
      return s;
    };
    if (!law_regions.empty() && d.background.type == "grid" && d.background.interpolation == "bilinear")
      throw Error("a bilinear background grid (interpolation \"bilinear\") with magnetic material (" +
                      quoted(magnetic_regions) +
                      "): the bilinear interpolant of B has kinks along the grid lines, so it is not curl-free, and "
                      "inside magnetic material its curl acts as currents; a nonlinear magnetic law needs a curl-free "
                      "background",
                  "/background/interpolation",
                  "Use \"interpolation\": \"hermite\" (the default: a bicubic flux function, whose B is "
                  "divergence-free, consistent with the flux and without kinks; its curl is the interpolation error, "
                  "which falls with the grid spacing).",
                  model::codes::background_bilinear_grid, json{{"regions", magnetic_regions}}.dump());
    if (!law_regions.empty() && is3d) {
      bool persistent = false;
      for (const Winding& w : d.windings)
        for (const Circuit& c : d.circuits)
          if (c.name == w.circuit && c.kind == Circuit::Kind::Persistent) persistent = true;
      if (persistent)
        throw Error("persistent circuits with nonlinear iron are not available in 3D yet", "/circuits",
                    "Use the axisymmetric engine, or linear iron (material kind 'linear').",
                    model::codes::route_not_implemented);
    }
    if (!law_regions.empty() && d.hts.enabled && !d.background.type.empty())
      throw Error(strcat("the critical-state ('hts') analysis is not available with a background field and a "
                         "nonlinear magnetic law (region", law_regions.size() > 1 ? "s " : " ", quoted(law_regions),
                         "): it linearizes iron at its mu_r and does not include a background field's drive of "
                         "magnetic regions, so it would disagree with the static solve, which evaluates the law at "
                         "the total field"),
                  "/hts",
                  "Give the background's magnet as windings instead of a 'background', or drop the 'hts' section "
                  "(the static solve then takes the background with the nonlinear law).",
                  model::codes::route_not_implemented);
  }
  // Full-wave analyses through a region of an object magnetic law. The static law's tangent and secant hold only well
  // below the material's relaxation and gyromagnetic frequencies, which full-wave sweeps reach, so a sweep needs the
  // reversible data of bh.small_signal whose frequency rows (of both tables) cover every swept frequency: the list, the
  // points of f_min/f_max, or the ends of a 3D adaptive band. With frequency-dependent data the eigenproblem would be
  // nonlinear in the frequency: eigenmodes through such a region are refused. Decided by the document, so that
  // validate, resolve, mesh and Design(...) refuse alike.
  if (d.fullwave.enabled) {
    std::map<std::string, std::vector<std::string>> object_regions;  // material -> its regions
    for (const Region& g : d.regions) {
      const Material& m = d.materials.at(g.material);
      if (m.kind == MaterialKind::Iron && m.bh.object) object_regions[g.material].push_back(g.name);
    }
    const FullWaveSpec& fw = d.fullwave;
    if (!object_regions.empty() && fw.modes > 0) {
      std::vector<std::string> mats;
      for (const auto& [name, regs] : object_regions) mats.push_back(name);
      throw model::msg::coded(
          "full-wave eigenmodes through a region of an object magnetic law (material " +
              model::msg::quoted_and(mats) + ") are not implemented: the reversible permeability depends on the "
              "frequency, so the eigenproblem is nonlinear in it",
          "/fullwave/modes",
          "Sweep the frequency instead (fullwave.frequencies, with reversible data covering them) and read the "
          "resonances from Z, or give the material a linear permeability for the eigenmode search.",
          model::codes::route_not_implemented,
          json{{"materials", mats}, {"operation", "fullwave.modes"}, {"implemented", false}});
    }
    // a 3D PML layer stretches one complex scalar reluctivity per element, not an object law's bias tensor
    if (d.symmetry == "3d")
      for (size_t i = 0; i < fw.pml.size(); ++i)
        for (size_t k = 0; k < fw.pml[i].at("regions").size(); ++k) {
          const std::string rn = fw.pml[i].at("regions").at(k).get<std::string>();
          const Region* g = d.find_region(rn);
          if (g && object_regions.count(g->material))
            throw model::msg::coded(
                "the PML layer region '" + rn + "' is of the object magnetic law of the material '" + g->material +
                    "': a 3D PML layer stretches one scalar reluctivity per element, not the law's bias tensor; not "
                    "implemented",
                strcat("/fullwave/pml/", i, "/regions/", k),
                "Give the PML layer a linear (or vacuum) material: the layer absorbs the outgoing wave and need not "
                "be the magnetic material.",
                model::codes::route_not_implemented,
                json{{"region", rn}, {"material", g->material}, {"implemented", false}});
        }
    std::vector<double> swept = fw.frequencies;
    if (fw.adaptive.enabled) swept.insert(swept.end(), {fw.adaptive.f_min_Hz, fw.adaptive.f_max_Hz});
    for (const auto& [name, regs] : object_regions) {
      if (swept.empty()) break;
      const Material& m = d.materials.at(name);
      const std::string where = "/materials/" + name + "/bh";
      json det = {{"material", name}, {"regions", regs}, {"model", m.bh.small_signal_model},
                  {"swept_f_min_Hz", *std::min_element(swept.begin(), swept.end())},
                  {"swept_f_max_Hz", *std::max_element(swept.begin(), swept.end())}};
      if (m.bh.small_signal_model != "reversible")
        throw model::msg::reversible_data_required(name, m.bh.small_signal_model, {}, det, where);
      const PermeabilityTable& p = m.bh.mu_r_parallel;
      const PermeabilityTable& t = m.bh.mu_r_transverse;
      const double lo = std::max(p.f_Hz.front(), t.f_Hz.front()), hi = std::min(p.f_Hz.back(), t.f_Hz.back());
      std::vector<double> uncovered;
      for (double f : swept)  // the rows' own ends are covered (relative 1e-9: f_min/f_max points are computed)
        if ((f < lo * (1 - 1e-9) || f > hi * (1 + 1e-9)) &&
            std::find(uncovered.begin(), uncovered.end(), f) == uncovered.end())
          uncovered.push_back(f);
      if (!uncovered.empty()) {
        det["rows_f_min_Hz"] = lo;
        det["rows_f_max_Hz"] = hi;
        det["uncovered_f_Hz"] = uncovered;
        throw model::msg::reversible_data_required(name, m.bh.small_signal_model, uncovered, det, where + "/small_signal");
      }
    }
  }
  // thin magnetic layers: the axisymmetric magnetostatic (A_phi) problems only
  for (size_t i = 0; i < d.curves.size(); ++i) {
    const Curve& c = d.curves[i];
    if (!c.thin_layer()) continue;
    const std::string where = strcat("/curves/", i, "/thickness");
    if (d.symmetry != "axisymmetric")
      throw Error(strcat("curve '", c.name, "' is a thin magnetic layer, which only axisymmetric designs support (this "
                         "design is '", d.symmetry, "')"),
                  where, "Mesh the shield through its thickness as a region with a linear or soft_magnetic material.");
    if (d.mesh.adapt.cycles > 0)
      throw Error(strcat("curve '", c.name, "' is a thin magnetic layer, and mesh.adapt cannot be used with thin "
                         "layers: its error indicator counts the layer's jump in B_n as error and refines the mesh "
                         "at the layer until it is too thin for the layer"),
                  "/mesh/adapt", "Remove mesh.adapt and refine by hand (mesh.size, the curve's surface_size), keeping "
                                 "the elements next to the layer several layer thicknesses high.");
    std::string other;
    if (d.fullwave.enabled) other = "fullwave";
    else if (d.cavity.enabled) other = "cavity";
    else if (d.hts.enabled) other = "hts";
    else if (d.electrostatics.enabled) other = "electrostatics";
    else if (d.mechanics.enabled) other = "mechanics";
    if (!other.empty())
      throw Error(strcat("curve '", c.name, "' is a thin magnetic layer, which the '", other,
                         "' analysis does not model (only the magnetostatic poloidal and azimuthal-pickup problems do)"),
                  where,
                  strcat("Remove the '", other, "' section, or mesh the shield through its thickness as a region "
                         "(docs/physics/thin_magnetic_layer.md, \"Not modelled\")."));
  }
  check_background(d);
  return d;
}

// The schema of the electromagnetic design format, as of 0.1.0.
static json em_design_schema() {
  // Hand-maintained; kept in sync with parse_design by tests/test_schema.py.
  json num = {{"oneOf", {{{"type", "number"}}, {{"type", "string"}, {"description", "expression over parameters"}}}}};
  json pt = {{"type", "array"}, {"items", num}, {"minItems", 2}, {"maxItems", 2}};
  json pt3 = {{"type", "array"}, {"items", num}, {"minItems", 3}, {"maxItems", 3}};
  json pt23 = {{"type", "array"}, {"items", num}, {"minItems", 2}, {"maxItems", 3}};  // (r, z) in 2D, (x, y, z) in 3D
  json str = {{"type", "string"}};
  json arr = {{"type", "array"}};
  json shape = {{"type", "object"},
                {"description", "one of rect{r,z,fillet}, frame{r,z,thickness,fillet}, "
                                "polygon{points,fillet,fillets} (points are [r,z] or [r,z,fillet]; 'fillets' is a "
                                "parallel list of per-vertex radii), contour{start,segments: [{line:[r,z]} | {ellipse:{center,axes,t}}]} "
                                "(exact elliptical arcs), disk{center,radius}, union[shapes], "
                                "difference[shapes], imported{} (2D imported meshes, mesh.file); cross-section (xsec) designs: (x, y) coordinates, rect{x,y}, "
                                "disk{pivot,arm,angle_deg,radius}"}};
  json solid = {{"type", "object"},
                {"description", "3D: box, cylinder, sphere, torus, cone, revolve{profile,angles}, extrude, step, "
                                "union, difference, intersection, imported (mesh.file); optional rotate/translate"}};
  json path = {{"type", "object"},
               {"description", "one of segment[[r,z],[r,z]], polyline{points,closed}, rect{r,z,fillet}, "
                               "arc{center,radius,angles}"}};
  json constraint = {{"type", "object"},
                     {"properties", {{"net_current", num}, {"flux", num}}},
                     {"additionalProperties", false},
                     {"minProperties", 1}, {"maxProperties", 1}};
  auto obj = [](json props, json required = json::array()) {
    json o = {{"type", "object"}, {"properties", props}, {"additionalProperties", false}};
    if (!required.empty()) o["required"] = required;
    return o;
  };
  json enabled = {{"oneOf", json::array({json{{"type", "boolean"}}, num})},
                  {"description", "the region exists only if this evaluates to nonzero"}};
  json region = obj({{"name", str}, {"shape", shape}, {"solid", solid}, {"material", str}, {"mesh_size", num},
                     {"surface_size", num}, {"enabled", enabled}, {"notes", str}},
                    {"name"});
  region["anyOf"] = {{{"required", {"shape"}}}, {{"required", {"solid"}}}};
  json winding = obj({{"name", str}, {"region", str}, {"type", {{"enum", {"azimuthal", "poloidal", "loop"}}}},
                      {"ampere_turns", num}, {"circuit", str}, {"turns", num}, {"axis", {{"type", "object"}}},
                      {"conductor", str}, {"notes", str}},
                     {"region", "type"});
  // powered by ampere_turns, or a member of a circuit with a number of turns
  winding["oneOf"] = {{{"required", {"ampere_turns"}}}, {{"required", {"circuit", "turns"}}}};
  json circuit = obj({{"name", str}, {"type", {{"enum", {"persistent", "current"}}}}, {"current", num},
                      {"flux_linkage", num}, {"notes", str}},
                     {"name", "type"});
  // ---- mechanical / thermal material blocks and analyses ----
  json mechanical = obj({{"E_Pa", num}, {"nu", num}, {"alpha", num}, {"notes", str}}, {"E_Pa", "nu"});
  json thermal_mat = obj({{"k_W_mK", {{"oneOf", json::array({num, json{{"type", "array"}}})}}}, {"notes", str}},
                         {"k_W_mK"});
  json mechanics =
      obj({{"supports", {{"type", "array"},
                         {"items", obj({{"region", str}, {"fix", {{"enum", {"all", "r", "z", "x", "y"}}}}, {"notes", str}},
                                       {"region"})}}},
           {"symmetry_planes", {{"type", "array"}}},  // 3D: [{"point": [x,y,z], "normal": [nx,ny,nz], "name"}]
           {"probes", {{"type", "array"}}},           // 3D: [[x, y, z], ...]
           {"external_field", {{"type", "object"}}},  // 3D: prescribed source (fullwave.source format)
           {"pressures", {{"type", "array"},
                          {"items", obj({{"on", str}, {"from", str}, {"p_Pa", num}, {"notes", str}},
                                        {"on", "p_Pa"})}}},
           {"cooldown", {{"type", "boolean"}}},
           {"magnetic_stress_form", {{"enum", {"dipole", "minkowski"}}}},
           {"notes", str}});
  json thermal_spec =
      obj({{"fixed", {{"type", "array"},
                      {"items", obj({{"region", str}, {"curve", str}, {"T_K", num}, {"notes", str}}, {"T_K"})}}},
           {"loads", {{"type", "array"},
                      {"items", obj({{"region", str}, {"W", num}, {"W_m3", num}, {"notes", str}}, {"region"})}}},
           {"probes", {{"type", "array"}}},  // 3D
           {"notes", str}},
          {"fixed"});
  // ---- end mechanical / thermal blocks ----
  const json bh_column = {{"type", "array"}, {"items", {{"anyOf", json::array({{{"type", "number"}}, {{"type", "string"}}})}}}};
  const json bh_rows = {{"type", "array"}, {"items", bh_column}};
  const json permeability_table = {{"type", "object"}, {"additionalProperties", false},
                                   {"required", {"f_Hz", "B_T", "re", "im"}},
                                   {"properties", {{"f_Hz", bh_column}, {"B_T", bh_column}, {"re", bh_rows}, {"im", bh_rows}}}};
  const json small_signal = {{"type", "object"}, {"additionalProperties", false},
                             {"properties", {{"model", {{"enum", model::msg::small_signal_models()}}},
                                             {"mu_r_parallel", permeability_table},
                                             {"mu_r_transverse", permeability_table}}}};
  const json curve_enum = {{"enum", {"anhysteretic", "initial", "normal", "unknown"}}};
  const json bh_table = {
      {"type", "object"}, {"additionalProperties", false}, {"required", {"law", "H_A_m"}},
      {"properties", {{"law", {{"const", "table"}}}, {"H_A_m", bh_column}, {"B_T", bh_column}, {"M_A_m", bh_column}, {"J_T", bh_column},
                      {"resolution", {{"type", "object"}, {"additionalProperties", false},
                                      {"properties", {{"H_A_m", num}, {"B_T", num}, {"M_A_m", num}, {"J_T", num}}}}},
                      {"repair", {{"enum", {"monotone_fit"}}}},
                      {"curve", curve_enum},
                      {"interpolation", {{"enum", {"monotone_cubic"}}}},
                      {"out_of_range", {{"enum", {"saturation", "approach_to_saturation", "error"}}}},
                      {"Ms_A_m", num}, {"T_K", num}, {"at_T_K", num}, {"source", str}}},
      {"oneOf", json::array({{{"required", {"B_T"}}}, {{"required", {"M_A_m"}}}, {{"required", {"J_T"}}}})}};
  // a single law of an analytic, expression or knee kind: its own keys, with the common ones (curve, T_K, at_T_K, source)
  auto bh_kind = [&](const std::string& kind, json props, json required) {
    props["law"] = {{"const", kind}};
    props["curve"] = curve_enum;
    props["T_K"] = num;
    props["at_T_K"] = num;
    props["source"] = str;
    json o = obj(props, required);
    return o;
  };
  json bh_singles = json::array({bh_table});
  for (const char* fam : {"langevin", "brillouin", "tanh", "froehlich_kennelly", "arctan"}) {
    json props = {{"Ms_A_m", num}, {"Js_T", num}, {"a_A_m", num}, {"mu_r_initial", num}};
    json req = {"law"};
    if (std::string(fam) == "brillouin") {
      props["J"] = num;
      req = {"law", "J"};
    }
    json o = bh_kind(fam, props, req);
    o["allOf"] = json::array({{{"oneOf", json::array({{{"required", {"Ms_A_m"}}}, {{"required", {"Js_T"}}}})}},
                              {{"oneOf", json::array({{{"required", {"a_A_m"}}}, {{"required", {"mu_r_initial"}}}})}}});
    bh_singles.push_back(o);
  }
  bh_singles.push_back(bh_kind("brauer", {{"k1_m_H", num}, {"k2_1_T2", num}, {"k3_m_H", num}}, {"law", "k1_m_H", "k2_1_T2", "k3_m_H"}));
  bh_singles.push_back(bh_kind("marrocco", {{"alpha", num}, {"tau", num}, {"c", num}, {"epsilon", num}}, {"law", "alpha", "tau", "c", "epsilon"}));
  bh_singles.push_back(bh_kind("smooth_knee", {{"mu_r", num}, {"B_sat_T", num}, {"knee_width_T", num}}, {"law", "mu_r", "B_sat_T"}));
  bh_singles.push_back(bh_kind("knee", {{"mu_r", num}, {"B_sat_T", num}, {"allow_c0", {{"type", "boolean"}}}}, {"law", "mu_r", "B_sat_T"}));
  bh_singles.push_back(bh_kind("expression",
                               {{"of", {{"type", "array"}, {"items", str}, {"minItems", 1}, {"maxItems", 1}}}, {"gives", str}, {"expr", str},
                                {"range", {{"type", "object"}}}, {"parameters", {{"type", "object"}, {"additionalProperties", num}}},
                                {"out_of_range", {{"enum", {"saturation", "error"}}}}},
                               {"law", "of", "gives", "expr", "range"}));
  const json bh_temperature = {
      {"type", "object"}, {"additionalProperties", false}, {"required", {"law", "at_T_K", "curves"}},
      {"properties", {{"law", {{"const", "temperature"}}}, {"at_T_K", num}, {"interpolation", {{"enum", {"linear_in_T"}}}}, {"source", str},
                      {"curves", {{"type", "array"}, {"minItems", 1},
                                  {"items", {{"allOf", json::array({{{"oneOf", bh_singles}}, {{"required", {"T_K"}}}})}}}}}}}};
  json bh_of_law = bh_singles;
  bh_of_law.push_back(bh_temperature);
  const json bh_effective = {
      {"type", "object"}, {"additionalProperties", false}, {"required", {"law", "of_law", "method", "sinusoidal"}},
      {"properties", {{"law", {{"const", "effective"}}}, {"of_law", {{"oneOf", bh_of_law}}},
                      {"method", {{"enum", {"simple_energy", "average_energy", "first_harmonic"}}}},
                      {"sinusoidal", {{"enum", {"H", "B"}}}}, {"range", {{"type", "object"}}},
                      {"out_of_range", {{"enum", {"saturation", "error"}}}}, {"source", str}}}};
  const json bh_plugin = {
      {"type", "object"}, {"additionalProperties", false}, {"required", {"law", "library"}},
      {"properties", {{"law", {{"const", "plugin"}}}, {"library", {{"type", "string"}, {"minLength", 1}}},
                      {"parameters", {{"type", "object"}}}, {"sha256", {{"type", "string"}, {"pattern", "^[0-9a-fA-F]{64}$"}}},
                      {"curve", curve_enum}, {"source", str}}}};
  json bh_all = bh_singles;
  bh_all.push_back(bh_temperature);
  bh_all.push_back(bh_effective);
  bh_all.push_back(bh_plugin);
  // the material's own law (not a member of a family or an effective curve's base) takes bh.small_signal; a plug-in is
  // an object law too
  for (json& o : bh_all) o["properties"]["small_signal"] = small_signal;
  json bh_one = {{"enum", {"knee", "table"}}};
  bh_all.insert(bh_all.begin(), bh_one);
  const json bh_schema = {{"oneOf", bh_all}};
  json material = obj({{"kind", {{"enum", {"vacuum", "linear", "soft_magnetic", "iron", "superconductor", "conductor"}}}},
                       {"mu_r", num}, {"eps_r", num}, {"tan_delta", num}, {"sigma_S_m", num}, {"bh", bh_schema}, {"B_sat", num}, {"B", arr}, {"H", arr},
                       {"density", num}, {"warm", {{"type", "boolean"}}}, {"cost_per_kg", num},
                       {"rf", {{"type", "object"}}},
                       {"mechanical", mechanical}, {"thermal", thermal_mat}},
                      {"kind"});
  json conductor = obj({{"law", {{"enum", {"nbti_bottura", "nb3sn_durham", "rebco_kim", "table"}}}},
                        {"T_op", num}, {"fill_factor", num}, {"C0", num}, {"alpha", num}, {"beta", num},
                        {"gamma", num}, {"p", num}, {"q", num}, {"Bc20", num}, {"Tc0", num}, {"strain", num},
                        {"Ca1", num}, {"Ca2", num}, {"eps_0a", num}, {"Jc0", num}, {"B0", num}, {"b_exp", num},
                        {"k_anis", num}, {"T_ref", num}, {"Tc", num}, {"m_T", num}, {"B_T", arr}, {"T_K", arr},
                        {"Jc", arr}, {"n_value", num}, {"E0", num}, {"tape_normal", pt}, {"B_min", num},
                        {"notes", str}});
  json hts_region = {{"oneOf", json::array({str,
                      obj({{"region", str}, {"conductor", str},
                           {"initial", {{"enum", {"zero_field_cooled", "field_cooled"}}}}, {"notes", str}},
                          {"region"})})}};
  return {
      {"$schema", "https://json-schema.org/draft/2020-12/schema"},
      {"title", "axionMultiPhysics design (axionmultiphysics.design/1)"},
      {"type", "object"},
      {"required", {"name", "regions"}},
      {"additionalProperties", false},
      {"properties",
       {{"schema", {{"const", "axionmultiphysics.design/1"}}},
        {"name", str},
        {"description", str},
        {"notes", str},
        {"symmetry", {{"enum", {"axisymmetric", "3d", "xsec", "planar"}}}},
        {"parameters", {{"type", "object"}, {"additionalProperties", num}}},
        {"materials", {{"type", "object"}, {"additionalProperties", material}}},
        {"conductors", {{"type", "object"}, {"additionalProperties", conductor}}},
        {"regions", {{"type", "array"}, {"items", region}}},
        {"curves", {{"type", "array"},
                    {"items", obj({{"name", str}, {"path", path}, {"material", str}, {"thickness", num},
                                   {"mesh_size", num},
                                   {"surface_size", num}, {"notes", str}},
                                  {"name", "path"})}}},
        {"windings", {{"type", "array"}, {"items", winding}}},
        {"circuits", {{"type", "array"}, {"items", circuit}}},
        {"superconductors",
         {{"type", "array"},
          {"items", obj({{"body", str}, {"azimuthal", constraint}, {"poloidal", constraint},
                         {"azimuthal_slit", {{"type", "boolean"}}},
                         {"axis", obj({{"origin", arr}, {"direction", arr}})}, {"notes", str}},
                        {"body"})}}},
        {"pickup", obj({{"type", {{"enum", {"azimuthal", "poloidal", "port"}}}}, {"conductor", str}, {"port", str},
                        {"port_boundary", str},
                        {"inside_point", pt}, {"toward", pt3}, {"notes", str}},
                       {"type"})},
        {"background", [&] {
           // the kinds' keys (each kind takes its own subset: docs/design_format.md, "Background field"); a sum's
           // terms are background objects of the other kinds
           json bg = obj({{"type", {{"enum", {"uniform", "grid", "loop", "dipole", "grid_A", "sum"}}}}, {"Bz", num},
                          {"B", arr}, {"axis", arr}, {"center", arr}, {"r", arr}, {"z", arr}, {"Br", arr},
                          {"Bz_grid", arr}, {"radius", num}, {"ampere_turns", num}, {"moment_A_m2", arr},
                          {"x", arr}, {"y", arr}, {"Ax", arr}, {"Ay", arr}, {"Az", arr}, {"file", str},
                          {"gauge", {{"enum", {"unspecified", "free_space"}}}}, {"psi", {{"type", "boolean"}}},
                          {"scale", num}, {"interpolation", {{"enum", {"hermite", "bilinear"}}}}, {"source", str},
                          {"notes", str}},
                         {"type"});
           bg["properties"]["terms"] = {{"type", "array"}, {"items", {{"type", "object"}}}, {"minItems", 1},
                                        {"maxItems", 256}};
           return bg;
         }()},
        {"solver", obj({{"static", obj({{"initial_guess", {{"enum", {"zero", "transparent", "linear",
                                                                       "secant_background"}}}},
                                         {"continuation", {{"oneOf", json::array({
                                             json{{"enum", {"auto"}}},
                                             obj({{"scale", {{"enum", {"sources"}}}},
                                                  {"factors", {{"type", "array"}, {"items", num}, {"minItems", 1}}}},
                                                 {"scale", "factors"})})}}},
                                         {"newton_rtol", num}, {"max_iterations", num}, {"gauge_refresh", num},
                                         {"linear", obj({{"tolerance", {{"enum", {"fixed", "eisenstat_walker"}}}},
                                                         {"preconditioner", {{"enum", {"tangent", "secant"}}}},
                                                         {"krylov", {{"enum", {"pcg", "fgmres"}}}},
                                                         {"lagging", num}, {"eta_max", num}})}})}})},
        {"fullwave", obj({{"frequencies", {{"type", "array"}, {"items", num}}}, {"f_min", num}, {"f_max", num},
                          {"points", num},
                          {"adaptive", obj({{"f_min_Hz", num}, {"f_max_Hz", num}, {"tolerance", num},
                                            {"max_solves", num}, {"initial_points", num},
                                            {"spacing", {{"enum", {"log", "linear"}}}}, {"dense_points", num},
                                            {"notes", str}}, {"f_min_Hz", "f_max_Hz"})},
                          {"boundary", {{"enum", {"radiation", "pec"}}}}, {"modes", num},
                          {"families", {{"type", "array"}, {"items", {{"enum", {"TE", "TM"}}}}}},
                          {"dtn_modes", num}, {"scene_frequency", num},
                          {"ports", {{"type", "array"}, {"items", obj({{"name", str}, {"region", str},
                            {"toward", pt3}, {"notes", str}}, {"name", "region", "toward"})}}},
                          {"source", {{"type", "object"}}}, {"source_check", {{"type", "boolean"}}},
                          {"source_regions", {{"type", "array"}, {"items", str}}},
                          {"source_controls",{{"type","array"},{"items",obj({{"name",str},
                            {"source",{{"type","object"}}},{"quadrature_order",num}},{"name","source"})}}},
                          {"source_quadrature_order", num},
                          {"pml", {{"type", "array"}, {"items", obj({{"regions", {{"type", "array"}, {"items", str}}},
                            {"type", {{"enum", {"cartesian", "cylindrical", "spherical"}}}}, {"center", arr},
                            {"axis", pt3}, {"scaling_factor", num}, {"curvature", num}, {"wavelength_m", num},
                            {"notes", str}}, {"regions"})}}},
                          {"thickness_m", num},
                          {"rf_only", {{"type","boolean"}}}, {"validation_loads",arr},
                          {"field_export_directory",str}, {"field_currents",{{"type","object"}}},
                          {"field_probes",{{"type","array"},{"items",pt3}}},
                          {"surface_quadrature_file",{{"type","string"}}},
                          {"surface_quadrature_order",{{"type","number"}}},
                          {"validation_shunt_R_ohm", arr}, {"target_f_Hz", num},
                          {"eigensolver", obj({{"method", {{"enum", {"ame", "shift_invert"}}}}, {"max_iter", num},
                                               {"tol", num}, {"max_steps", num}, {"completeness_steps", num},
                                               {"notes", str}})},
                          {"notes", str}})},
        // (r, z) in 2D, (x, y) in xsec, (x, y, z) in 3D; form_factor.B0 is 2D only, length/end_cap_material xsec only,
        // mode_overlaps 3D only (the parser enforces this per symmetry)
        {"cavity", obj({{"interior_point", pt23}, {"form_factor", obj({{"B_ref_point", pt23},
                                                                       {"B0", {{"enum", {"applied", "static"}}}},
                                                                       {"notes", str}})},
                        {"losses", {{"type", "boolean"}}}, {"wall_material", str}, {"length", num},
                        {"end_cap_material", str}, {"allow_lossless_walls", {{"type", "boolean"}}},
                        {"mode_overlaps", {{"type", "boolean"}}}, {"wall_samples", {{"type", "boolean"}}},
                        {"notes", str}})},
        {"hts", obj({{"regions", {{"type", "array"}, {"items", hts_region}, {"minItems", 1}}},
                     {"drive", obj({{"t_ramp", num}, {"t_hold", num}, {"t_hold_end", num},
                                    {"ramp_down", {{"type", "boolean"}}}, {"scale", num}, {"cycles", num}})},
                     {"waveform", obj({{"times", {{"type", "array"}, {"items", num}}},
                                       {"scales", {{"type", "array"}, {"items", num}}}},
                                      {"times", "scales"})},
                     {"steps_per_segment", num},
                     {"field_of_view", {{"type", "array"}, {"items", pt}}},
                     {"newton_tol", num}, {"max_newton", num}, {"e_floor", num}, {"profile_points", num},
                     {"notes", str}},
                    {"regions"})},
        {"electrostatics", obj({{"boundary", {{"enum", {"open", "grounded"}}}}, {"notes", str}})},
        {"benchmarks", arr},
        {"scan", obj({{"f_min", num}, {"f_max", num}, {"live_time", num}, {"model", str}, {"E_over_N", num},
                      {"C_QCD", num}, {"rho_DM", num}, {"Q_axion", num}, {"Theta95", num}, {"ma_fa", num}})},
        {"cost", obj({{"model", str}, {"a", num}, {"kappa", num}, {"p_energy", num}, {"p_area", num},
                      {"iron_cost_per_kg", num}, {"cold_envelope", {{"enum", {"bounding_cylinder"}}}},
                      {"B_peak_cap", num}, {"sc_wall_cap", num}, {"load_line_cap", num}})},
        {"mesh", obj({{"order", num}, {"size", num}, {"surface_size", num}, {"domain_radius", num},
                      {"domain_solid",solid}, {"symmetry",arr}, {"remove_pec",{{"type","boolean"}}},
                      {"file",str}, {"info_file",str},
                      {"far_size",num},{"surface_layer",num},{"threads",num},{"algorithm3d",num},{"curvature_points",num},{"geometry_order",num},
                      {"extend_from_boundary",num},{"optimize_netgen",{{"type","boolean"}}},
                      {"domain_center_z", num},
                      {"refinements", {{"oneOf", num["oneOf"]},
                                       {"description", "uniform refinements of the generated mesh; the parser refuses them with mesh.adapt"}}},
                      {"adapt", obj({{"cycles", num}, {"tol", num}, {"reduction", num}, {"max_elements", num},
                                     {"watch", {{"type", "array"}, {"minItems", 1},
                                                {"items", {{"enum", {"Psi", "L_p", "W_mag", "Gamma"}}}}}}})}})},
        {"mechanics", mechanics},
        {"thermal", thermal_spec}}}};
}

json design_schema() { return model::add_model_branch(em_design_schema()); }

json resolved_geometry(const Design& d) {
  const bool is3d = d.symmetry == "3d";
  json regions = json::array(), curves = json::array(), materials = json::object();
  for (const auto& g : d.regions) {
    const Material& m = d.materials.at(g.material);
    json r = {{"name", g.name}, {"material", g.material}, {"kind", material_kind_label(m)}};
    if (is3d) r["solid"] = g.solid.resolved();
    else r["shape"] = g.shape.resolved();
    if (g.mesh_size > 0) r["mesh_size"] = g.mesh_size;
    if (g.surface_size > 0) r["surface_size"] = g.surface_size;
    regions.push_back(r);
  }
  for (const auto& c : d.curves) {
    const Material& m = d.materials.at(c.material);
    curves.push_back({{"name", c.name}, {"material", c.material}, {"kind", material_kind_label(m)}, {"path", c.path.resolved()}});
  }
  for (const auto& [name, m] : d.materials)
    materials[name] = {{"kind", material_kind_label(m)}, {"mu_r", m.mu_r}, {"eps_r", m.eps_r}, {"tan_delta", m.tan_delta},
                       {"sigma_S_m", m.sigma_S_m}, {"rf_model", m.rf.model}};
  for (const auto& [name, m] : d.materials)
    if (m.bh.object) materials[name]["bh"] = m.bh.summary;
  for (const auto& [name, m] : d.materials)
    if (m.bh.kind == "plugin" && m.kind == MaterialKind::Iron)
      materials[name]["mu_r"] = std::isfinite(m.bh.plugin_mu_r) ? json(m.bh.plugin_mu_r) : json(nullptr);
  json mesh = {{"order", d.mesh.order}, {"size", d.mesh.size}, {"surface_size", d.mesh.surface_size},
               {"domain_radius", d.mesh.domain_radius}, {"domain_center_z", d.mesh.domain_center_z},
               {"symmetry", d.mesh.symmetry}, {"remove_pec", d.mesh.remove_pec}};
  if (!d.mesh.domain_solid.is_null()) mesh["domain_solid"] = d.mesh.domain_solid;
  json out = {{"name", d.name}, {"symmetry", d.symmetry}, {"parameters", d.parameters}, {"regions", regions},
              {"curves", curves}, {"disabled_regions", d.disabled_regions}, {"materials", materials}, {"mesh", mesh}};
  if (d.pickup) {
    const auto& p = *d.pickup;
    const char* k = p.kind == Pickup::Kind::Azimuthal ? "azimuthal" : (p.kind == Pickup::Kind::Poloidal ? "poloidal" : "port");
    out["pickup"] = {{"type", k}, {"conductor", p.conductor}, {"port", p.port}};
    if (!p.port_boundary.empty()) out["pickup"]["port_boundary"] = p.port_boundary;
  }
  write_findings(out, d.findings);
  return out;
}

json finding_json(const EmFinding& f) {
  json j = error_json(f.error);
  j.erase("ok");
  switch (f.kind) {
    case EmFinding::Kind::error: j["kind"] = "error"; break;
    case EmFinding::Kind::unavailable: j["kind"] = "unavailable"; break;
    case EmFinding::Kind::deferred: j["kind"] = "deferred"; break;
    case EmFinding::Kind::warning: j["kind"] = "warning"; break;
    case EmFinding::Kind::info: j["kind"] = "info"; break;
  }
  return j;
}

void write_findings(json& out, const std::vector<EmFinding>& findings) {
  if (findings.empty()) return;
  json list = json::array();
  for (const EmFinding& f : findings) list.push_back(finding_json(f));
  out["findings"] = std::move(list);
}

void append_finding(Design& d, EmFinding f) {
  AXMP_REQUIRE(f.kind == EmFinding::Kind::deferred || f.kind == EmFinding::Kind::warning ||
                   f.kind == EmFinding::Kind::info,
               "internal: a finding of kind \"" + finding_json(f).value("kind", std::string()) +
                   "\" is a refusal and is thrown, never listed (" +
                   (f.error.code().empty() ? std::string("no code") : f.error.code()) + ": " + f.error.message() + ")");
  d.findings.push_back(std::move(f));
}

json validate_json(const Design& d, bool command_line) {
  json out = command_line ? json{{"ok", true}, {"name", d.name}, {"regions", d.regions.size()},
                                 {"curves", d.curves.size()}, {"windings", d.windings.size()}}
                          : json{{"ok", true}, {"name", d.name}, {"parameters", d.parameters}};
  // What only the mesh decides is listed as deferred (decided at `mesh` and `solve`), for the designs where it can
  // refuse: a grid background with a nonlinear magnetic law (its edge across that material). Listed here only, never
  // in the design's findings, so it does not reach results.json.
  std::vector<EmFinding> listed = d.findings;
  bool law = false;
  for (const Region& g : d.regions) law = law || d.materials.at(g.material).kind == MaterialKind::Iron;
  bool grid = d.background.type == "grid" || d.background.type == "grid_A";
  for (const Background& t : d.background.terms) grid = grid || t.type == "grid" || t.type == "grid_A";
  if (law && grid)
    listed.push_back({EmFinding::Kind::deferred,
                      Error("whether the edge of the background grid crosses magnetic material with a nonlinear law "
                            "(refused: the background jumps to zero at the edge, a current sheet inside that "
                            "material) is decided on the mesh, at `mesh` and `solve`",
                            "/background",
                            "Make the grid's r and z ranges cover the magnetic material with a margin.",
                            model::codes::background_grid_edge)});
  // A plug-in law is loaded and checked only by a solve with plug-ins enabled: whether it loads is decided there.
  for (const auto& [name, m] : d.materials)
    if (m.kind == MaterialKind::Iron && m.bh.kind == "plugin")
      listed.push_back({EmFinding::Kind::deferred,
                        Error("the magnetic-law plug-in '" + m.bh.doc.value("library", std::string()) + "' of the material '" + name +
                                  "' is loaded and checked only by a solve with plug-ins enabled; whether it loads (and the "
                                  "material's mu_r, its initial slope) is decided there",
                              "/materials/" + name + "/bh",
                              "Solve with `axmp solve --allow-plugins` or `Design.solve(allow_plugins=True)`: loading a plug-in "
                              "runs its code. Validation, resolve, meshing and the MCP server never load one.",
                              model::codes::law_plugin_refused)});
  write_findings(out, listed);
  return out;
}

}  // namespace axmp::spec
