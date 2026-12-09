// General background fields: the 3D evaluator of BackgroundField (the kinds uniform with a vector and a centre, placed
// grid, loop, dipole, grid_A, sum; per-term flags) against independent references.
//   1. loop: B, A, the scalar potential on both branches and the gradient at the points of the design's test T1
//      (on and near the axis down to 1e-12 radii, near the wire down to 1e-6 radii, far away), in the default frame
//      and in a tilted, shifted frame; references from tests/reference/background_sources_reference.py (paired
//      Biot-Savart quadrature, the complete-elliptic form near the wire, the solid angle by quadrature, Cartesian
//      quadrature of the gradient), read from cpp/tests/data/background_sources_reference.json;
//   2. dipole closed forms; a small loop far away against its dipole, to O((a/r)^2);
//   3. uniform with a vector and a centre: B, A = B x (x - c)/2, chi; the spellings of the default path;
//   4. frames: a placed grid and a loop against the same kind in the default frame (rotated and shifted query), and
//      independence of the hidden in-plane axes (a query rotated about the axis gives the rotated field);
//   5. grid_A: the interpolant at reference points (non-uniform box, end cells, faces, nodes, outside), a cubic
//      polynomial A reproduced to round-off, div B = 0 (trace of the gradient), B continuous across cell faces, the
//      rate 3 of curl(I A) against the loop kind on uniform grids;
//   6. sums, scale, the per-term queries (n_terms, axis, free_space, psi_enabled, center_given, eval_psi), chi of a
//      sum, source_distance, the 3D edge distance and tangential field of a grid_A box and of a placed grid,
//      legacy() and axisymmetric_about_z().
// The interface is cpp/include/axionmultiphysics/background.hpp (the kinds: docs/design_format.md, "General background
// kinds", and docs/physics/general_backgrounds.md). Conventions this test fixes: G[3 i + j] = dB_i/dx_j; chi's branch argument 0 is the default
// branch -sgn(z) I (2 pi - Omega)/(4 pi), 1 is chi_disc = sgn(z) I Omega/(4 pi); a BackgroundField is built from
// spec::parse_design(doc).background. On a tree without the interface the test compiles and fails at run time.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "axionmultiphysics/background.hpp"
#include "axionmultiphysics/spec.hpp"

using json = nlohmann::json;
using V3 = std::array<double, 3>;

namespace {

int failures = 0, checks = 0;
void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    if (failures < 60) std::printf("FAIL: %s\n", what.c_str());
    ++failures;
  }
}
std::string num(double x) {
  char b[64];
  std::snprintf(b, sizeof b, "%.6g", x);
  return b;
}
const double kPi = 3.14159265358979323846;
const double kMu0 = 1.25663706212e-6;

V3 v3(const json& j) { return {j[0].get<double>(), j[1].get<double>(), j[2].get<double>()}; }
double norm(const V3& a) { return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }
V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
V3 add(const V3& a, const V3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
V3 mul(double s, const V3& a) { return {s * a[0], s * a[1], s * a[2]}; }
double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V3 cross(const V3& a, const V3& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
V3 unit(const V3& a) { return mul(1.0 / norm(a), a); }
double dist(const V3& a, const V3& b) { return norm(sub(a, b)); }

// rotation matrix about `axis` by `deg` (Rodrigues), applied to a vector
struct Rot {
  double m[3][3];
  Rot(V3 axis, double deg) {
    axis = unit(axis);
    const double t = deg * kPi / 180, c = std::cos(t), s = std::sin(t);
    const double K[3][3] = {{0, -axis[2], axis[1]}, {axis[2], 0, -axis[0]}, {-axis[1], axis[0], 0}};
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        double kk = 0;
        for (int l = 0; l < 3; ++l) kk += K[i][l] * K[l][j];
        m[i][j] = (i == j ? 1.0 : 0.0) + s * K[i][j] + (1 - c) * kk;
      }
  }
  V3 operator()(const V3& v) const {
    return {m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2], m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2]};
  }
  V3 T(const V3& v) const {
    return {m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2], m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
            m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2]};
  }
};

std::string source_dir() {
#ifdef AXMP_SOURCE_DIR
  return AXMP_SOURCE_DIR;
#else
  return ".";
#endif
}

// A minimal 3D design that carries `background` (one small vacuum region far from everything).
json design_with(const json& background) {
  return {{"schema", "axionmultiphysics.design/1"},
          {"name", "background_sources_unit"},
          {"symmetry", "3d"},
          {"regions", json::array({{{"name", "probe"},
                                    {"solid", {{"sphere", {{"center", {0.0, 0.0, 0.0}}, {"radius", 0.05}}}}},
                                    {"material", "vacuum"}}})},
          {"mesh", {{"size", 0.5}, {"order", 1}}},
          {"background", background}};
}

json loop_block(const json& L) {
  return {{"type", "loop"}, {"center", L["center"]}, {"axis", L["axis"]}, {"radius", L["radius"]},
          {"ampere_turns", L["ampere_turns"]}};
}

// ------------------------------------------------------------------------------------------------ detection
template <class T, class = void>
struct has_general_interface : std::false_type {};
template <class T>
struct has_general_interface<
    T, std::void_t<decltype(std::declval<const T&>().eval(static_cast<const double*>(nullptr), static_cast<double*>(nullptr),
                                                          static_cast<double*>(nullptr))),
                   decltype(std::declval<const T&>().gradB(static_cast<const double*>(nullptr), static_cast<double*>(nullptr))),
                   decltype(std::declval<const T&>().chi(static_cast<const double*>(nullptr), 0)),
                   decltype(std::declval<const T&>().eval_psi(static_cast<const double*>(nullptr), static_cast<double*>(nullptr))),
                   decltype(std::declval<const T&>().n_terms()), decltype(std::declval<const T&>().legacy())>>
    : std::true_type {};

// ------------------------------------------------------------------------------------------------ the tests
template <class BG>
struct Suite {
  json ref;

  static BG make(const json& background) { return BG(axmp::spec::parse_design(design_with(background)).background); }

  static void field(const BG& bg, const V3& x, V3& B, V3& A) {
    double b[3], a[3];
    bg.eval(x.data(), b, a);
    B = {b[0], b[1], b[2]};
    A = {a[0], a[1], a[2]};
  }
  static V3 Bof(const BG& bg, const V3& x) {
    V3 B, A;
    field(bg, x, B, A);
    return B;
  }

  // 1. the loop at the T1 points
  void loop_points(const json& L, bool default_frame) {
    const BG bg = make(loop_block(L));
    const double a = L["radius"].get<double>(), I = L["ampere_turns"].get<double>();
    const V3 c = v3(L["center"]), e3 = unit(v3(L["axis"]));
    const std::string frame = default_frame ? "default frame" : "tilted frame";
    check(bg.has_potential(), "loop: has_potential");
    for (const json& p : L["points"]) {
      const std::string lab = "loop (" + frame + ") at " + p["label"].get<std::string>();
      const V3 x = v3(p["x"]), Br = v3(p["B"]), Ar = v3(p["A"]);
      V3 B, A;
      field(bg, x, B, A);
      const double delta = p["wire_distance"].get<double>(), rho = p["rho"].get<double>();
      // the conditioning of a - rho near the wire: 1e-15 a/delta; in the tilted frame the point is rebuilt
      // through a rotation and a shift of size ~2.5 a, ten times that
      const double tol = std::max(1e-10, (default_frame ? 1e-15 : 1e-14) * a / delta);
      const bool near_axis = rho < 1e-3 * a;
      if (default_frame) {
        // components in the loop's own frame, each relative to itself: B_rho near the axis is 1e-12 of |B|
        V3 rh = {x[0], x[1], 0.0};
        const double r = norm(rh);
        if (r > 0) rh = mul(1.0 / r, rh);
        const V3 ph = cross(e3, rh);
        const double tl = near_axis ? 1e-13 : tol;
        const double br = dot(B, rh), brr = dot(Br, rh), bz = B[2], bzr = Br[2];
        check(std::fabs(br - brr) <= tl * std::fabs(brr) + 1e-16 * norm(Br),
              lab + ": B_rho " + num(br) + " vs " + num(brr) + " (tol " + num(tl) + ")");
        check(std::fabs(bz - bzr) <= tl * std::fabs(bzr) + 1e-16 * norm(Br), lab + ": B_z " + num(bz) + " vs " + num(bzr));
        check(std::fabs(dot(B, ph)) <= 1e-15 * norm(Br), lab + ": no B_phi");
        const double ap = dot(A, ph), apr = dot(Ar, ph);
        check(std::fabs(ap - apr) <= tl * std::fabs(apr) + (r == 0 ? 0.0 : 1e-300),
              lab + ": A_phi " + num(ap) + " vs " + num(apr));
        if (r > 0)
          check(std::fabs(dot(A, rh)) + std::fabs(A[2]) <= 1e-15 * std::fabs(apr), lab + ": A is azimuthal");
        else
          check(norm(A) == 0.0, lab + ": A = 0 on the axis");
      } else {
        check(norm(sub(B, Br)) <= tol * norm(Br), lab + ": |dB|/|B| " + num(norm(sub(B, Br)) / norm(Br)));
        // A near the axis: rho rebuilt from x through a rotation carries an absolute error ~1e-16 |x - c|
        check(norm(sub(A, Ar)) <= std::max(tol * norm(Ar), 1e-13 * norm(Br) * a),
              lab + ": |dA| " + num(norm(sub(A, Ar))) + " (|A| " + num(norm(Ar)) + ")");
      }
      // B = mu0 H: the absolute scale is mu0 I / a; the sign of the current: B_z on the axis is positive for I > 0
      if (p["label"] == "axis")
        check(dot(B, e3) > 0 && std::fabs(dot(B, e3) - kMu0 * I * a * a /
                                                           (2 * std::pow(a * a + std::pow(dot(sub(x, c), e3), 2), 1.5))) <=
                                    1e-13 * norm(Br),
              lab + ": B on the axis = mu0 I a^2 / (2 (a^2 + z^2)^1.5), along +axis for positive ampere_turns");
      // the scalar potential, absolute (Paxton's form is accurate to ~1e-15 I in absolute terms), plus the
      // conditioning of the point (|grad chi| times a rounding of x)
      if (p.contains("chi0")) {
        const double cond = 1e-15 * (norm(Br) / kMu0) * (dist(x, c) + a);
        for (int br = 0; br < 2; ++br) {
          const double want = p[br == 0 ? "chi0" : "chi1"].get<double>(), got = bg.chi(x.data(), br);
          check(std::fabs(got - want) <= 1e-14 * std::fabs(I) + cond,
                lab + ": chi (branch " + std::to_string(br) + ") " + num(got) + " vs " + num(want) + ", diff " +
                    num(got - want) + " A");
        }
      }
      if (p.contains("G")) {
        double G[9];
        bg.gradB(x.data(), G);
        double gmax = 0, err = 0;
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j) {
            const double r = p["G"][i][j].get<double>();
            gmax = std::max(gmax, std::fabs(r));
            err = std::max(err, std::fabs(G[3 * i + j] - r));
          }
        // fourth-order differences of the closed form (design 3.2: truncation 1e-12, round-off 1e-13); the consumers
        // need about six digits: ceiling 1e-8 of the gradient's scale, max|G| or |B| over the distance to the wire
        // where the gradient vanishes (at the loop's centre G = 0 and the reference holds quadrature noise of 2e-17
        // and 4e-17 T/m against a scale |B|/a of 0.098 T/m; the evaluator's differences give 0 there exactly)
        const double gscale = std::max(gmax, norm(Br) / delta);
        check(err <= 1e-8 * gscale, lab + ": gradB max error / gradient scale " + num(err / gscale));
      }
    }
  }

  // the jump of the default branch across the plane outside the loop, and the disc branch's across the disc
  void loop_branches(const json& L) {
    const BG bg = make(loop_block(L));
    const double a = L["radius"].get<double>(), I = L["ampere_turns"].get<double>();
    const V3 c = v3(L["center"]), e3 = unit(v3(L["axis"]));
    V3 e1 = unit(cross(e3, V3{0.3, 0.7, 0.1}));
    const double eps = 1e-9 * a;
    auto at = [&](double rho, double z) { return add(c, add(mul(rho, e1), mul(z, e3))); };
    for (double rho : {1.7 * a, 4.0 * a}) {
      const V3 up = at(rho, eps), dn = at(rho, -eps);
      check(std::fabs((bg.chi(dn.data(), 0) - bg.chi(up.data(), 0)) - I) <= 1e-7 * std::fabs(I),
            "loop chi branch 0: jump I across the plane outside the loop (rho " + num(rho / a) + " a)");
      check(std::fabs(bg.chi(dn.data(), 1) - bg.chi(up.data(), 1)) <= 1e-7 * std::fabs(I),
            "loop chi branch 1: continuous outside the loop");
    }
    for (double rho : {0.0, 0.5 * a}) {
      const V3 up = at(rho, eps), dn = at(rho, -eps);
      check(std::fabs(bg.chi(dn.data(), 0) - bg.chi(up.data(), 0)) <= 1e-7 * std::fabs(I),
            "loop chi branch 0: continuous through the disc");
      check(std::fabs(std::fabs(bg.chi(up.data(), 1) - bg.chi(dn.data(), 1)) - std::fabs(I)) <= 1e-7 * std::fabs(I),
            "loop chi branch 1: jump I across the disc");
    }
    // far away: branch 1 decays, branch 0 tends to -+I/2
    const V3 far = at(0.0, 1e4 * a);
    check(std::fabs(bg.chi(far.data(), 1)) <= 1e-7 * std::fabs(I), "loop chi branch 1 vanishes at infinity");
    check(std::fabs(bg.chi(far.data(), 0) + 0.5 * I) <= 1e-7 * std::fabs(I), "loop chi branch 0 tends to -I/2 above");
  }

  // 2. dipole; a small loop far away
  void dipole() {
    const json& D = ref["dipole"];
    const BG bg = make({{"type", "dipole"}, {"center", D["center"]}, {"moment_A_m2", D["moment_A_m2"]}});
    check(bg.has_potential(), "dipole: has_potential");
    for (const json& p : D["points"]) {
      const V3 x = v3(p["x"]), Br = v3(p["B"]), Ar = v3(p["A"]);
      V3 B, A;
      field(bg, x, B, A);
      check(norm(sub(B, Br)) <= 1e-13 * norm(Br), "dipole B at " + p["x"].dump());
      check(norm(sub(A, Ar)) <= 1e-13 * norm(Ar), "dipole A at " + p["x"].dump());
      const double chi = bg.chi(x.data(), 0), cr = p["chi"].get<double>();
      check(std::fabs(chi - cr) <= 1e-13 * std::fabs(cr), "dipole chi at " + p["x"].dump());
      double G[9], gm = 0, err = 0;
      bg.gradB(x.data(), G);
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
          gm = std::max(gm, std::fabs(p["G"][i][j].get<double>()));
          err = std::max(err, std::fabs(G[3 * i + j] - p["G"][i][j].get<double>()));
        }
      check(err <= 1e-12 * gm, "dipole gradB at " + p["x"].dump() + ": " + num(err / gm));
    }
    const V3 x0 = v3(D["points"][0]["x"]);
    check(std::fabs(bg.source_distance(x0.data()) - dist(x0, v3(D["center"]))) <= 1e-14,
          "dipole: source_distance is the distance to the dipole point");
    const json& F = ref["far_loop"];
    const BG lp = make(loop_block(F));
    const double a = F["radius"].get<double>(), I = F["ampere_turns"].get<double>();
    const V3 m = mul(I * kPi * a * a, unit(v3(F["axis"])));
    const BG dp = make({{"type", "dipole"}, {"center", F["center"]}, {"moment_A_m2", {m[0], m[1], m[2]}}});
    for (const json& p : F["points"]) {
      const V3 x = v3(p["x"]), Br = v3(p["B"]);
      const V3 Bl = Bof(lp, x), Bd = Bof(dp, x);
      check(norm(sub(Bl, Br)) <= 1e-10 * norm(Br), "far loop B against the reference at " + p["x"].dump());
      const double ar = p["a_over_r"].get<double>();
      // the octupole correction: measured coefficient 1.0 (reference self-check); ceiling 3
      check(norm(sub(Bl, Bd)) <= 3 * ar * ar * norm(Bd),
            "loop at r >= 100 a equals its dipole to O((a/r)^2): " + num(norm(sub(Bl, Bd)) / norm(Bd)));
    }
  }

  // 3. uniform with a vector and a centre
  void uniform() {
    const V3 B0 = {0.002, -0.0013, 0.01}, p = {0.05, -0.2, 0.3};
    const BG bg = make({{"type", "uniform"}, {"B", {B0[0], B0[1], B0[2]}}, {"center", {p[0], p[1], p[2]}}});
    check(!bg.legacy(), "uniform with B off z and a centre is off the default path");
    check(!bg.axisymmetric_about_z(), "uniform with B off z is not axisymmetric about z");
    for (const V3& x : {V3{0.1, 0.2, -0.3}, V3{-1.0, 0.5, 2.0}, V3{0.0, 0.0, 0.0}}) {
      V3 B, A;
      field(bg, x, B, A);
      const V3 Ar = mul(0.5, cross(B0, sub(x, p)));
      check(norm(sub(B, B0)) <= 1e-15 * norm(B0), "uniform B");
      check(norm(sub(A, Ar)) <= 1e-15 * (norm(B0) * (norm(x) + norm(p))), "uniform A = B x (x - c)/2");
      check(std::fabs(bg.chi(x.data(), 0) + dot(B0, sub(x, p)) / kMu0) <= 1e-12 * norm(B0) / kMu0 * (norm(x) + norm(p)),
            "uniform chi = -B . (x - c)/mu0");
      double G[9];
      bg.gradB(x.data(), G);
      double g = 0;
      for (double v : G) g = std::max(g, std::fabs(v));
      check(g == 0.0, "uniform gradB = 0");
    }
    check(std::isinf(bg.source_distance(V3{0, 0, 0}.data())), "uniform: no source point");
    // the spellings of the default path (docs/design_format.md): the same object as {"Bz": b}
    const double b = 0.37;
    const BG legacy = make({{"type", "uniform"}, {"Bz", b}});
    check(legacy.legacy() && legacy.axisymmetric_about_z(), "{Bz} is the default path");
    const std::vector<json> same = {
        {{"type", "uniform"}, {"B", {0.0, 0.0, b}}},
        {{"type", "uniform"}, {"Bz", b}, {"axis", {0.0, 0.0, 2.0}}},
        {{"type", "uniform"}, {"Bz", b}, {"center", {0.0, 0.0, 0.7}}},
        {{"type", "uniform"}, {"B", {0.0, 0.0, b}}, {"center", {0.0, 0.0, -1.2}}},
        {{"type", "uniform"}, {"Bz", b}, {"psi", true}}};
    for (const json& s : same) {
      const BG o = make(s);
      check(o.legacy(), "canonical to the default path: " + s.dump());
      for (const V3& x : {V3{0.1, 0.2, -0.3}, V3{-1.0, 0.5, 2.0}}) {
        V3 B1, A1, B2, A2;
        field(o, x, B1, A1);
        field(legacy, x, B2, A2);
        check(B1 == B2 && A1 == A2, "bit-equal to {Bz}: " + s.dump());
      }
    }
    const BG neg = make({{"type", "uniform"}, {"B", {0.0, 0.0, -b}}, {"center", {0.0, 0.0, 0.4}}});
    check(neg.legacy() && Bof(neg, V3{0.3, 0.1, 0.2})[2] == -b, "{B: [0, 0, -b]} with a centre on the axis is {Bz: -b}");
    const BG off = make({{"type", "uniform"}, {"Bz", b}, {"center", {0.1, 0.0, 0.0}}});
    check(!off.legacy(), "a centre off the z axis is off the default path");
    V3 B, A;
    field(off, V3{0.1, 0.0, 0.5}, B, A);
    check(norm(A) <= 1e-17, "uniform about the line through the centre: A vanishes on that line");
  }

  // 4. frames
  void frames() {
    // a placed grid: the (r, z) table of a smooth field laid about the line through c along `axis`
    json r = json::array(), z = json::array(), Br = json::array(), Bz = json::array();
    const int nr = 9, nz = 13;
    for (int i = 0; i < nr; ++i) r.push_back(0.05 * i);
    for (int j = 0; j < nz; ++j) z.push_back(-0.3 + 0.05 * j);
    for (int j = 0; j < nz; ++j)
      for (int i = 0; i < nr; ++i) {
        // the field of a loop of radius 0.6 at z = 0.9 (smooth over the table), its leading terms: B_z = 1 - 0.3 z^2
        // + 0.15 r^2, B_r = 0.3 r z (divergence-free to first order is all the frame test needs)
        const double rr = 0.05 * i, zz = -0.3 + 0.05 * j;
        Br.push_back(0.3 * rr * zz);
        Bz.push_back(1.0 - 0.3 * zz * zz + 0.15 * rr * rr);
      }
    const json g0 = {{"type", "grid"}, {"r", r}, {"z", z}, {"Br", Br}, {"Bz_grid", Bz}};
    json gp = g0;
    const V3 c = {0.07, -0.11, 0.05}, ax = {0.3, -0.4, 0.8};
    gp["center"] = {c[0], c[1], c[2]};
    gp["axis"] = {ax[0], ax[1], ax[2]};
    const BG d0 = make(g0), d1 = make(gp);
    check(d0.legacy() && !d1.legacy(), "grid: default and placed");
    check(d1.has_grid() && !d1.bilinear(), "placed grid: has_grid, Hermite");
    // the rotation taking z to the axis: any one; the field of an axisymmetric kind does not depend on which
    const V3 e3 = unit(ax);
    const V3 rot_axis = cross(V3{0, 0, 1}, e3);
    const double ang = std::acos(e3[2]) * 180 / kPi;
    const Rot Q(rot_axis, ang);
    std::mt19937_64 gen(5);
    std::uniform_real_distribution<double> U(-0.25, 0.25);
    double worst = 0, worstA = 0;
    for (int k = 0; k < 40; ++k) {
      const V3 xl = {U(gen), U(gen), U(gen)};  // inside the table (r < 0.36 < 0.4, |z| < 0.25 < 0.3)
      const V3 x = add(c, Q(xl));
      V3 B0, A0, B1, A1;
      field(d0, xl, B0, A0);
      field(d1, x, B1, A1);
      worst = std::max(worst, norm(sub(B1, Q(B0))) / norm(B0));
      worstA = std::max(worstA, norm(sub(A1, Q(A0))) / std::max(norm(A0), 1e-30));
      // the gradient rotates as a tensor: G1 = Q G0 Q^T
      double G0[9], G1[9];
      d0.gradB(xl.data(), G0);
      d1.gradB(x.data(), G1);
      double gm = 0, ge = 0;
      for (int i = 0; i < 9; ++i) gm = std::max(gm, std::fabs(G0[i]));
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
          double q = 0;
          for (int l = 0; l < 3; ++l)
            for (int m = 0; m < 3; ++m) q += Q.m[i][l] * G0[3 * l + m] * Q.m[j][m];
          ge = std::max(ge, std::fabs(G1[3 * i + j] - q));
        }
      check(ge <= 1e-12 * gm + 1e-15, "placed grid: gradB rotates as a tensor");
    }
    check(worst <= 1e-13, "placed grid: B(x) = Q B0(Q^T (x - c)), worst " + num(worst));
    check(worstA <= 1e-13, "placed grid: A(x) = Q A0(Q^T (x - c)), worst " + num(worstA));
    // the placed grid's z is measured from the centre along the axis: the table's box in the frame
    const V3 inside = add(c, mul(0.29, e3)), outside = add(c, mul(0.31, e3));
    check(d1.edge_distance(inside.data()) < 0 && d1.edge_distance(outside.data()) > 0,
          "placed grid: edge_distance in the frame (z' = 0.3 is the cut)");
    check(std::fabs(d1.edge_distance(outside.data()) - 0.01) <= 1e-12, "placed grid: distance to the cut 0.01");
    check(std::fabs(d1.edge_distance(c.data()) + 0.3) <= 1e-12,
          "placed grid: at the centre the nearest cut is z' = +-0.3 (the side on the axis is not a cut): " +
              num(d1.edge_distance(c.data())));
    // loop: a non-normalized axis is the same object; the field of a query rotated about the axis is rotated
    const json L = ref["loop_tilted"];
    const BG l1 = make(loop_block(L));
    json L2 = loop_block(L);
    const V3 lax = v3(L["axis"]);
    L2["axis"] = {3.7 * lax[0], 3.7 * lax[1], 3.7 * lax[2]};
    const BG l2 = make(L2);
    const V3 lc = v3(L["center"]);
    double w2 = 0, w3 = 0;
    for (int k = 0; k < 30; ++k) {
      const V3 x = add(lc, V3{U(gen) * 3, U(gen) * 3, U(gen) * 3});
      const V3 b1 = Bof(l1, x), b2 = Bof(l2, x);
      w2 = std::max(w2, norm(sub(b1, b2)) / norm(b1));
      for (double deg : {23.0, 141.0, 270.0}) {
        const Rot R(lax, deg);
        const V3 xr = add(lc, R(sub(x, lc)));
        w3 = std::max(w3, norm(sub(Bof(l1, xr), R(b1))) / norm(b1));
      }
    }
    check(w2 <= 1e-14, "loop: the axis need not be normalized (" + num(w2) + ")");
    check(w3 <= 1e-13, "loop: rotating the query about the axis rotates the field (hidden e1, e2): " + num(w3));
    // the placed kinds' axis information (for Psi): the line through the centre along the axis
    auto info = l1.axis(0);
    check(info.axisymmetric, "loop: axis(0).axisymmetric");
    const V3 pt = {info.point[0], info.point[1], info.point[2]}, dr = {info.dir[0], info.dir[1], info.dir[2]};
    check(norm(cross(unit(dr), unit(lax))) <= 1e-15, "loop: axis(0).dir along the axis");
    check(norm(cross(sub(pt, lc), unit(lax))) <= 1e-15, "loop: axis(0).point on the axis");
  }

  // 5. grid_A
  void grid_A() {
    const json& G = ref["grid_A"];
    json blk = {{"type", "grid_A"}, {"x", G["x"]}, {"y", G["y"]}, {"z", G["z"]}, {"Ax", G["Ax"]},
                {"Ay", G["Ay"]}, {"Az", G["Az"]}, {"gauge", "free_space"}};
    const BG bg = make(blk);
    check(!bg.legacy() && !bg.axisymmetric_about_z() && bg.has_grid() && !bg.has_potential(),
          "grid_A: off the default path, not axisymmetric, a grid, no scalar potential");
    check(bg.n_terms() == 1 && bg.free_space(0) && !bg.axis(0).axisymmetric, "grid_A: one free-space term");
    double bmax = 0, amax = 0;
    for (const json& p : G["points"]) {
      bmax = std::max(bmax, norm(v3(p["B"])));
      amax = std::max(amax, norm(v3(p["A"])));
    }
    for (const json& p : G["points"]) {
      const V3 x = v3(p["x"]);
      V3 B, A;
      field(bg, x, B, A);
      if (p.value("outside", false)) {
        check(norm(B) == 0.0 && norm(A) == 0.0, "grid_A: zero outside the box at " + p["x"].dump());
        continue;
      }
      // the same scheme, other arithmetic: round-off of a 6 x 6 x 6 stencil with slopes formed on the fly
      check(norm(sub(B, v3(p["B"]))) <= 1e-11 * bmax,
            "grid_A: B = curl of the C1 tricubic interpolant at " + p["x"].dump() + ", error / max|B| " +
                num(norm(sub(B, v3(p["B"]))) / bmax));
      check(norm(sub(A, v3(p["A"]))) <= 1e-12 * amax, "grid_A: A at " + p["x"].dump());
    }
    // the box's edge distance and the tangential field at its nearest face, from inside
    const double x1 = G["x"].back();
    const V3 q = {x1 - 0.01, 0.5 * (G["y"][2].get<double>() + G["y"][3].get<double>()), -0.4};
    check(std::fabs(bg.edge_distance(q.data()) + 0.01) <= 1e-12, "grid_A: edge_distance inside = -distance to the face");
    const V3 qo = {x1 + 0.02, 0.0, -0.4};
    check(std::fabs(bg.edge_distance(qo.data()) - 0.02) <= 1e-12, "grid_A: edge_distance outside = distance to the box");
    const V3 Bf = Bof(bg, V3{x1 * (1 - 1e-15), q[1], q[2]});
    const double bt = std::hypot(Bf[1], Bf[2]);
    check(std::fabs(bg.tangential_at_edge(q.data()) - bt) <= 1e-9 * norm(Bf),
          "grid_A: tangential_at_edge = |B_t| on the nearest face (+x): " + num(bg.tangential_at_edge(q.data())) + " vs " + num(bt));
    // a cubic polynomial in each variable is reproduced (design 3.5: 2.7e-15 with five-point slopes, 1.6e-2 with three)
    std::vector<double> gx = {-0.3, -0.21, -0.1, 0.0, 0.05, 0.17, 0.3}, gy = {-0.2, -0.1, 0.02, 0.1, 0.2, 0.33},
                        gz = {-0.4, -0.3, -0.12, 0.0, 0.1, 0.25, 0.31, 0.4};
    auto Apoly = [](const V3& p) -> V3 {
      const double x = p[0], y = p[1], z = p[2];
      return {0.3 * y * y * y - 0.2 * x * y * z + 0.5 * z * z * x + 0.1 * x * x * x * y * z * z,
              -0.4 * z * z * z + 0.7 * x * x * y + 0.2 * x * y * y * z * z * z,
              0.6 * x * x * x - 0.1 * y * y * z + 0.25 * x * y * z};
    };
    auto Bpoly = [](const V3& p) -> V3 {
      const double x = p[0], y = p[1], z = p[2];
      // curl of Apoly
      const double dAz_dy = -0.2 * y * z + 0.25 * x * z, dAy_dz = -1.2 * z * z + 0.6 * x * y * y * z * z;
      const double dAx_dz = -0.2 * x * y + 1.0 * z * x + 0.2 * x * x * x * y * z, dAz_dx = 1.8 * x * x + 0.25 * y * z;
      const double dAy_dx = 1.4 * x * y + 0.2 * y * y * z * z * z, dAx_dy = 0.9 * y * y - 0.2 * x * z + 0.1 * x * x * x * z * z;
      return {dAz_dy - dAy_dz, dAx_dz - dAz_dx, dAy_dx - dAx_dy};
    };
    json ax = json::array(), ay = json::array(), az = json::array();
    for (double zz : gz)
      for (double yy : gy)
        for (double xx : gx) {
          const V3 a = Apoly({xx, yy, zz});
          ax.push_back(a[0]);
          ay.push_back(a[1]);
          az.push_back(a[2]);
        }
    const BG pg = make({{"type", "grid_A"}, {"x", gx}, {"y", gy}, {"z", gz}, {"Ax", ax}, {"Ay", ay}, {"Az", az},
                        {"gauge", "free_space"}});
    std::uniform_real_distribution<double> Ux(-0.3, 0.3), Uy(-0.2, 0.33), Uz(-0.4, 0.4);
    std::mt19937_64 gen(17);
    double wb = 0, bm = 0, wdiv = 0, wjump = 0;
    for (int k = 0; k < 200; ++k) {
      const V3 x = {Ux(gen), Uy(gen), Uz(gen)};
      const V3 B = Bof(pg, x), Be = Bpoly(x);
      wb = std::max(wb, norm(sub(B, Be)));
      bm = std::max(bm, norm(Be));
      double Gm[9];
      pg.gradB(x.data(), Gm);
      double gmax = 0;
      for (double v : Gm) gmax = std::max(gmax, std::fabs(v));
      wdiv = std::max(wdiv, std::fabs(Gm[0] + Gm[4] + Gm[8]) / gmax);
    }
    check(wb <= 1e-12 * bm, "grid_A: a cubic polynomial A per variable is reproduced, error / max|B| " + num(wb / bm));
    check(wdiv <= 1e-11, "grid_A: div B = 0 pointwise (trace of gradB / max|gradB|) " + num(wdiv));
    // C1: B continuous across cell faces (the tensor product of C1 factors), on the reference grid
    for (size_t i = 1; i + 1 < G["x"].size(); ++i) {
      const double xf = G["x"][i].get<double>();
      const V3 l = Bof(bg, V3{xf - 1e-11, 0.03, -0.33}), r = Bof(bg, V3{xf + 1e-11, 0.03, -0.33});
      wjump = std::max(wjump, norm(sub(l, r)) / norm(l));
    }
    check(wjump <= 1e-8, "grid_A: B continuous across the faces of cells " + num(wjump));
    // rate 3 of curl(I A) against the loop kind on uniform grids (design 3.5: 1.9e-5, 2.2e-6, 2.7e-7, rate 3.0;
    // a loop of radius 1.5 centred 2.3 away, the unit cube with four cells of padding). The error is the RMS over the
    // 200 points: the maximum over random points is a noisy estimator of the rate (measured on the implementation:
    // 3.01 to 3.34 between h = 1/16 and 1/32 over five sets of 200 points, these points giving 3.34, against 3.01 to
    // 3.10 for the RMS; at these points RMS errors 1.14e-5, 1.16e-6, 1.45e-7 at h = 1/8, 1/16, 1/32, rate 3.005)
    const json src = {{"type", "loop"}, {"center", {0.6, 2.2, -0.4}}, {"axis", {0.3, 1.0, 0.2}}, {"radius", 1.5},
                      {"ampere_turns", 1.0e4}};
    const BG lp = make(src);
    std::vector<double> errs;
    std::uniform_real_distribution<double> Uq(-0.5, 0.5);
    std::vector<V3> pts;
    for (int k = 0; k < 200; ++k) pts.push_back({Uq(gen), Uq(gen), Uq(gen)});
    double bref = 0;
    for (const V3& x : pts) bref += dot(Bof(lp, x), Bof(lp, x));
    bref = std::sqrt(bref / pts.size());
    for (int n : {8, 16, 32}) {
      std::vector<double> nodes;
      for (int i = -n / 2 - 4; i <= n / 2 + 4; ++i) nodes.push_back(static_cast<double>(i) / n);
      json Ax = json::array(), Ay = json::array(), Az = json::array();
      for (double zz : nodes)
        for (double yy : nodes)
          for (double xx : nodes) {
            V3 B, A;
            field(lp, V3{xx, yy, zz}, B, A);
            Ax.push_back(A[0]);
            Ay.push_back(A[1]);
            Az.push_back(A[2]);
          }
      const BG ga = make({{"type", "grid_A"}, {"x", nodes}, {"y", nodes}, {"z", nodes}, {"Ax", Ax}, {"Ay", Ay},
                          {"Az", Az}, {"gauge", "free_space"}});
      double e = 0;
      for (const V3& x : pts) e += dot(sub(Bof(ga, x), Bof(lp, x)), sub(Bof(ga, x), Bof(lp, x)));
      errs.push_back(std::sqrt(e / pts.size()) / bref);
    }
    const double rate = std::log2(errs[1] / errs[2]);
    check(std::fabs(rate - 3.0) <= 0.3, "grid_A: rate of B between h = 1/16 and 1/32 is 3 (" + num(rate) + "; errors " +
                                            num(errs[0]) + ", " + num(errs[1]) + ", " + num(errs[2]) + ")");
    check(errs[2] <= 1e-6, "grid_A: RMS error at h = 1/32 " + num(errs[2]) + " (design: 2.7e-7, maximum)");
  }

  // 6. sums and the per-term queries
  void sums() {
    const json loop = {{"type", "loop"}, {"center", {0.0, 0.0, -0.3}}, {"axis", {0.0, 0.0, 1.0}}, {"radius", 0.4},
                       {"ampere_turns", -350.0}, {"scale", 3.0}};
    const json dip = {{"type", "dipole"}, {"center", {1.2, 0.0, 0.0}}, {"moment_A_m2", {0.0, 0.0, 150.0}}};
    const json amb = {{"type", "uniform"}, {"B", {2.0e-5, 0.0, -4.5e-5}}, {"psi", false}};
    const json mag = {{"type", "uniform"}, {"Bz", 0.01}, {"center", {0.05, 0.0, 0.0}}};
    const json s = {{"type", "sum"}, {"scale", 2.0}, {"terms", {loop, dip, amb, mag}}};
    const BG bs = make(s);
    const BG b1 = make(loop), b2 = make(dip), b3 = make(amb), b4 = make(mag);
    check(bs.n_terms() == 4, "sum: four terms");
    check(!bs.legacy() && !bs.axisymmetric_about_z(), "sum: off the default path, not axisymmetric about z");
    check(bs.has_potential(), "sum of analytic kinds has a scalar potential");
    check(bs.psi_enabled(0) && bs.psi_enabled(1) && !bs.psi_enabled(2) && bs.psi_enabled(3), "sum: psi_enabled per term");
    check(!bs.center_given(2) && bs.center_given(3), "sum: center_given of the uniform terms");
    check(bs.free_space(0) && bs.free_space(1) && bs.free_space(2) && bs.free_space(3), "analytic terms are free-space");
    for (const V3& x : {V3{0.1, 0.2, 0.3}, V3{-0.5, 0.4, -0.1}, V3{0.6, -0.6, 0.9}}) {
      V3 B, A, Bk, Ak, Bsum{0, 0, 0}, Asum{0, 0, 0}, Apsi{0, 0, 0}, Bterms{0, 0, 0};
      field(bs, x, B, A);
      int k = 0;
      for (const BG* t : {&b1, &b2, &b3, &b4}) {
        field(*t, x, Bk, Ak);
        Bsum = add(Bsum, mul(2.0, Bk));
        Asum = add(Asum, mul(2.0, Ak));
        if (k != 2) Apsi = add(Apsi, mul(2.0, Ak));
        double bt[3], at[3];
        bs.eval_term(k, x.data(), bt, at);
        const V3 Bt = {bt[0], bt[1], bt[2]};
        Bterms = add(Bterms, Bt);
        check(norm(sub(Bt, mul(2.0, Bk))) <= 1e-14 * norm(Bk), "sum: eval_term(k) is the term's part of eval (scales included)");
        ++k;
      }
      check(norm(sub(B, Bsum)) <= 1e-14 * norm(Bsum), "sum: B adds, top-level scale times each term's");
      check(norm(sub(B, Bterms)) <= 1e-14 * norm(Bsum), "sum: the terms' parts add up to eval");
      check(norm(sub(A, Asum)) <= 1e-14 * norm(Asum), "sum: A adds");
      double ap[3];
      bs.eval_psi(x.data(), ap);
      check(norm(sub(V3{ap[0], ap[1], ap[2]}, Apsi)) <= 1e-14 * norm(Apsi), "sum: eval_psi leaves out the psi: false term");
      double chis = 0;
      for (const BG* t : {&b1, &b2, &b3, &b4}) chis += 2.0 * t->chi(x.data(), 1);
      check(std::fabs(bs.chi(x.data(), 1) - chis) <= 1e-13 * std::fabs(chis), "sum: chi adds");
      // source distance: the nearest wire or dipole point
      const double dw = std::hypot(std::hypot(x[0], x[1]) - 0.4, x[2] + 0.3), dd = dist(x, V3{1.2, 0, 0});
      check(std::fabs(bs.source_distance(x.data()) - std::min(dw, dd)) <= 1e-14, "sum: source_distance");
    }
    // the loop's scale: 3 x (-350) ampere-turns, right-handed about +z: B_z at its centre is negative
    check(Bof(b1, V3{0, 0, -0.3})[2] < 0 &&
              std::fabs(Bof(b1, V3{0, 0, -0.3})[2] - kMu0 * (-1050.0) / (2 * 0.4)) <= 1e-13 * 1050 * kMu0 / 0.8,
          "loop: B at the centre = mu0 I/(2 a) with I = scale x ampere_turns");
    // a sum with a grid term: no scalar potential; grid queries go to the grid term
    const json ga = ref["grid_A"];
    const json gterm = {{"type", "grid_A"}, {"x", ga["x"]}, {"y", ga["y"]}, {"z", ga["z"]}, {"Ax", ga["Ax"]},
                        {"Ay", ga["Ay"]}, {"Az", ga["Az"]}, {"gauge", "unspecified"}};
    const BG sg = make({{"type", "sum"}, {"terms", {gterm, dip}}});
    check(!sg.has_potential() && sg.has_grid(), "sum with a grid_A term: no potential, has_grid");
    check(!sg.free_space(0) && sg.free_space(1), "grid_A with gauge unspecified is not free-space");
    const V3 q = {ga["x"].back().get<double>() + 0.02, 0.0, -0.4};
    check(std::fabs(sg.edge_distance(q.data()) - 0.02) <= 1e-12, "sum: edge_distance is the grid term's");
    // axisymmetric about z: coaxial loop, axial dipole, a sum of such; not with a tilt or an offset
    const auto axi = [&](const json& b) { return make(b).axisymmetric_about_z(); };
    check(axi({{"type", "loop"}, {"center", {0.0, 0.0, 0.2}}, {"axis", {0.0, 0.0, -1.0}}, {"radius", 0.3}, {"ampere_turns", 1.0}}),
          "coaxial loop (axis -z) is axisymmetric about z");
    check(axi({{"type", "dipole"}, {"center", {0.0, 0.0, -0.4}}, {"moment_A_m2", {0.0, 0.0, 2.0}}}),
          "axial dipole is axisymmetric about z");
    check(!axi({{"type", "loop"}, {"center", {1e-3, 0.0, 0.2}}, {"axis", {0.0, 0.0, 1.0}}, {"radius", 0.3}, {"ampere_turns", 1.0}}),
          "loop off the axis is not axisymmetric about z");
    check(!axi({{"type", "loop"}, {"center", {0.0, 0.0, 0.2}}, {"axis", {1e-3, 0.0, 1.0}}, {"radius", 0.3}, {"ampere_turns", 1.0}}),
          "tilted loop is not axisymmetric about z");
    check(!axi({{"type", "dipole"}, {"center", {0.0, 0.0, -0.4}}, {"moment_A_m2", {0.1, 0.0, 2.0}}}),
          "tilted dipole is not axisymmetric about z");
    check(axi({{"type", "sum"}, {"terms", {{{"type", "loop"}, {"center", {0.0, 0.0, 0.2}}, {"axis", {0.0, 0.0, 1.0}},
                                            {"radius", 0.3}, {"ampere_turns", 1.0}},
                                           {{"type", "uniform"}, {"Bz", 0.1}}}}}),
          "sum of a coaxial loop and an axial uniform field is axisymmetric about z");
    check(!axi({{"type", "grid_A"}, {"x", ga["x"]}, {"y", ga["y"]}, {"z", ga["z"]}, {"Ax", ga["Ax"]}, {"Ay", ga["Ay"]},
                {"Az", ga["Az"]}, {"gauge", "free_space"}}),
          "grid_A is never axisymmetric about z");
    // an axisymmetric-about-z background off the default path serves the meridional queries (the 2D engine's)
    const BG ax = make({{"type", "loop"}, {"center", {0.0, 0.0, 0.2}}, {"axis", {0.0, 0.0, 1.0}}, {"radius", 0.3},
                        {"ampere_turns", 1.0e3}});
    double br, bz;
    ax.B(0.17, -0.05, br, bz);
    const V3 B3 = Bof(ax, V3{0.17, 0.0, -0.05});
    check(std::fabs(br - B3[0]) <= 1e-14 * norm(B3) && std::fabs(bz - B3[2]) <= 1e-14 * norm(B3),
          "coaxial loop: B(r, z) equals the 3D evaluator");
    V3 B3b, A3b;
    field(ax, V3{0.17, 0.0, -0.05}, B3b, A3b);
    check(std::fabs(ax.psi(0.17, -0.05) - 0.17 * A3b[1]) <= 1e-14 * std::fabs(0.17 * A3b[1]),
          "coaxial loop: psi(r, z) = r A_phi of the 3D evaluator");
  }

  int run() {
    const std::string path = source_dir() + "/cpp/tests/data/background_sources_reference.json";
    std::ifstream in(path);
    if (!in) {
      std::printf("FAIL: cannot read %s\n", path.c_str());
      return 1;
    }
    in >> ref;
    const auto guarded = [](const char* name, auto&& f) {
      try {
        f();
      } catch (const std::exception& e) {
        check(false, std::string(name) + ": exception: " + e.what());
      }
    };
    guarded("loop default frame", [&] { loop_points(ref["loop_default"], true); });
    guarded("loop tilted frame", [&] { loop_points(ref["loop_tilted"], false); });
    guarded("loop branches", [&] { loop_branches(ref["loop_tilted"]); });
    guarded("dipole", [&] { dipole(); });
    guarded("uniform", [&] { uniform(); });
    guarded("frames", [&] { frames(); });
    guarded("grid_A", [&] { grid_A(); });
    guarded("sums", [&] { sums(); });
    std::printf("%d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
  }
};

}  // namespace

int main() {
  if constexpr (has_general_interface<axmp::BackgroundField>::value) {
    Suite<axmp::BackgroundField> s;
    return s.run();
  } else {
    std::printf("FAIL: BackgroundField has no 3D evaluator (eval, gradB, chi, eval_psi, n_terms, legacy): the general "
                "background kinds are not implemented\n");
    return 1;
  }
}
