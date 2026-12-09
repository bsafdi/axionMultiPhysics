// The law report of a material of kind soft_magnetic (`axmp material`, Design.material_report, the MCP tool
// material_report): what the law is, its initial permeability and saturation polarization, a fixed sample of it, the
// extremes of its permeabilities on that sample, its checks, the design's findings at the material and the assumptions
// every single-valued B-H law carries. It uses only the scalar interface of BHLaw (H, dHdB, energy, nu0, range,
// report), so that every kind of law, legacy or object, is reported by the same code; what a law states about itself is
// read from report().details.
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "axionmultiphysics/core.hpp"
#include "axionmultiphysics/materials.hpp"
#include "bh_laws.hpp"
#include "axionmultiphysics/spec.hpp"
#include "axionmultiphysics/units.hpp"
#include "model_errors.hpp"
#include "spec_internal.hpp"

namespace axmp {

namespace {

using json = nlohmann::json;

json number_or_null(double x) { return std::isfinite(x) ? json(x) : json(nullptr); }

// The legacy laws' scheme in words: what lies between the given points and beyond them.
std::string legacy_scheme(const LawReport& rep) {
  const json& d = rep.details;
  if (rep.kind == "knee")
    return "H = B/(mu0 mu_r) up to B_sat, then slope 1/mu0 (a closed form whose differential permeability jumps at "
           "B_sat)";
  std::string s = d.value("interpolation", std::string());
  const std::string c = d.contains("continuation") && d.at("continuation").is_string() ? d.at("continuation").get<std::string>()
                                                                                       : std::string();
  if (!c.empty()) s += (s.empty() ? "" : "; ") + c;
  return s;
}

// The legacy table compared with the object form of the same rows (H_A_m = the legacy H, B_T = the legacy B), built by
// the parser of the object form: accepted or refused (with the parser's code and message), and, when accepted, the
// largest relative difference of H between the two at the midpoints of the legacy table's segments.
json legacy_object_form(const spec::Design& d, const std::string& name, const spec::Material& m, const BHLaw& legacy) {
  const json mat = {{"kind", "soft_magnetic"}, {"bh", {{"law", "table"}, {"H_A_m", m.bh.H}, {"B_T", m.bh.B}}}};
  spec::Material obj;
  obj.name = name;
  obj.kind = spec::MaterialKind::Iron;
  try {
    spec::detail::parse_magnetic_law(spec::detail::Node{mat, "/materials/" + name, &d.parameters}, obj);
  } catch (const Error& e) {
    return {{"accepted", false}, {"code", e.code().empty() ? json(nullptr) : json(e.code())}, {"message", e.message()}};
  }
  const std::unique_ptr<BHLaw> law = make_bh(obj.bh);
  // the legacy table's nodes: the origin is a node whether or not the rows give it (TableBH)
  std::vector<double> B = m.bh.B;
  if (B.empty() || m.bh.B[0] != 0.0 || m.bh.H[0] != 0.0) B.insert(B.begin(), 0.0);
  double worst = 0.0;
  for (size_t i = 0; i + 1 < B.size(); ++i) {
    const double Bm = 0.5 * (B[i] + B[i + 1]);
    const double Ho = law->H(Bm);
    worst = std::max(worst, std::fabs(legacy.H(Bm) - Ho) / Ho);
  }
  return {{"accepted", true}, {"mu_r_initial", obj.mu_r}, {"largest_relative_difference_H", worst}};
}

}  // namespace

json material_report(const spec::Design& d, const std::string& material, const std::vector<double>& at_B_T) {
  namespace E = axmp::model::msg;
  const auto it = d.materials.find(material);
  if (it == d.materials.end()) {
    std::string list;
    for (const auto& kv : d.materials) list += (list.empty() ? "" : ", ") + kv.first;
    throw Error("unknown material '" + material + "'", "/materials", "Define it under \"materials\" or use one of: " + list + ".");
  }
  const spec::Material& m = it->second;
  const std::string where = "/materials/" + material;
  if (m.kind != spec::MaterialKind::Iron)
    throw E::magnetic_not_applicable("material '" + material + "' is of kind '" + spec::material_kind_label(m) +
                                         "'; the law report is for kind soft_magnetic",
                                     where,
                                     "Name a material of kind \"soft_magnetic\" (or its older name \"iron\"): only a "
                                     "soft-magnetic material has a B-H law.");
  for (double B : at_B_T)
    if (!(std::isfinite(B) && B >= 0.0))
      throw Error("the field values at which the law is evaluated must be finite numbers >= 0 (T)", "",
                  "Give |B| in tesla: the laws are odd, H(-B) = -H(B).");

  // a plug-in is loaded only by a solve with plug-ins enabled: its report is the deferred record, without loading it
  if (m.bh.kind == "plugin") {
    json out = m.bh.summary;
    out["material"] = material;
    out["note"] = "a plug-in law is loaded and checked only by a solve with plug-ins enabled (axmp solve --allow-plugins, "
                  "Design.solve(allow_plugins=True)); its checks are then in results.plugins";
    return out;
  }
  const double mu0 = units::mu0;
  const std::unique_ptr<BHLaw> law = make_bh(m.bh);
  const LawReport rep = law->report();
  const json& det = rep.details;
  const std::string form = det.value("form", std::string("object"));
  const bool legacy = form == "legacy";
  const double B_max = rep.range.B_max_T;

  // the initial relative permeability: the material's mu_r, which is the law's for every object law (bit for bit) and
  // the knee's parameter; the legacy table's own slope at the origin otherwise (its material mu_r is a separate value)
  double mu_r_initial = m.mu_r;
  if (det.contains("mu_r_initial") && det.at("mu_r_initial").is_number()) mu_r_initial = det.at("mu_r_initial").get<double>();
  else if (legacy && rep.kind == "table") mu_r_initial = 1.0 / (mu0 * law->nu0());
  const auto [J_sat, J_source] = bhlaws::saturation_polarization(rep);

  // the sample: B = 0, then 401 points log-spaced over five decades below 10 B_ref (80 per decade)
  double B_ref = std::isfinite(B_max) ? B_max : J_sat;
  if (!(std::isfinite(B_ref) && B_ref > 0.0)) B_ref = 1.0;  // a law without magnetization (a knee with mu_r 1)
  const int n = 402;
  std::vector<double> sB(n), sH(n), sM(n), sec(n), dif(n);
  std::vector<bool> sx(n);
  for (int k = 0; k < n; ++k) {
    const double B = k == 0 ? 0.0 : B_ref * std::pow(10.0, -4.0 + 5.0 * (k - 1) / 400.0);
    const double H = law->H(B);
    sB[k] = B;
    sH[k] = H;
    sM[k] = B / mu0 - H;
    sec[k] = k == 0 ? mu_r_initial : B / (mu0 * H);
    dif[k] = 1.0 / (mu0 * law->dHdB(B));
    sx[k] = B > B_max;
  }
  int kmax_sec = 0, kmax_dif = 0, kmin_dif = 0;
  for (int k = 1; k < n; ++k) {
    if (sec[k] > sec[kmax_sec]) kmax_sec = k;
    if (dif[k] > dif[kmax_dif]) kmax_dif = k;
    if (dif[k] < dif[kmin_dif]) kmin_dif = k;
  }
  auto extreme = [&](const std::vector<double>& v, int k) { return json{{"value", v[k]}, {"B_T", sB[k]}}; };

  // the checks: the law's own (a table's below_vacuum, units_suspect, ends_before_saturation) and its admissibility
  json checks = json::object();
  if (det.contains("checks") && det.at("checks").is_object()) checks = det.at("checks");
  if (det.contains("admissibility") && det.at("admissibility").is_object()) checks["admissibility"] = det.at("admissibility");
  else checks["admissibility"] = {{"result", legacy ? "not_checked" : "by_construction"}};

  json findings = json::array();
  for (const spec::EmFinding& f : d.findings) {
    const std::string& w = f.error.where();
    if (w == where || w.rfind(where + "/", 0) == 0) findings.push_back(spec::finding_json(f));
  }

  const std::string curve = det.contains("curve") && det.at("curve").is_string() ? det.at("curve").get<std::string>() : "unknown";
  json assumptions = {
      "a single-valued (anhysteretic or normal) curve: no remanence, no hysteresis loss, no minor loops",
      "the magnetic state after cooling: a curve measured at another temperature, or before a thermal cycle, may not "
      "describe the part as used",
      "mechanical stress (machining, mounting, thermal contraction) changes soft-magnetic curves",
      "the curve kind (`curve`) decides how small-signal analyses may use it"};
  if (curve == "unknown") assumptions.push_back("the data do not say whether the curve is anhysteretic, initial or normal");
  if (det.value("interpolation", json()) == "linear_in_T")
    assumptions.push_back(
        "between the curves' temperatures the magnetization is interpolated linearly in temperature at fixed H: an "
        "assumption, exact only where the magnetization varies linearly with temperature; add a curve near the operating "
        "temperature to remove it");

  auto object_or_null = [&](const char* key) {
    return det.contains(key) && det.at(key).is_object() ? det.at(key) : json(nullptr);
  };
  json out = {
      {"material", material},
      {"law", {{"kind", rep.kind}, {"form", form}, {"isotropic", rep.isotropic}, {"symmetric_tangent", rep.symmetric_tangent},
               {"range", {{"B_max_T", number_or_null(B_max)}}}, {"details", det}}},
      {"mu_r_initial", mu_r_initial},
      {"J_saturation_T", number_or_null(J_sat)},
      {"J_saturation_source", J_source},
      {"mu_r_max_secant", extreme(sec, kmax_sec)},
      {"mu_r_max_differential", extreme(dif, kmax_dif)},
      {"mu_r_min_differential", extreme(dif, kmin_dif)},
      {"checks", checks},
      {"continuation", object_or_null("continuation")},
      {"resampling", object_or_null("resampling")},
      {"mu_r_differential_spread",
       det.contains("mu_r_differential_spread") && det.at("mu_r_differential_spread").is_number() ? det.at("mu_r_differential_spread")
                                                                                                    : json(nullptr)},
      {"curve", curve},
      {"T_K", det.contains("T_K") && det.at("T_K").is_number() ? det.at("T_K") : json(nullptr)},
      {"source", det.contains("source") && det.at("source").is_string() ? det.at("source") : json(nullptr)},
      {"findings", findings},
      {"assumptions", assumptions},
      {"sample", {{"rule", "B = 0 and 401 points log-spaced from 1e-4 to 10 times B_ref (80 per decade)"},
                  {"B_ref_T", B_ref}, {"B_T", sB}, {"H_A_m", sH}, {"M_A_m", sM}, {"mu_r_secant", sec},
                  {"mu_r_differential", dif}, {"extrapolated", sx}}}};
  if (!at_B_T.empty()) {
    std::vector<double> H, g, w;
    std::vector<bool> x;
    for (double B : at_B_T) {
      H.push_back(law->H(B));
      g.push_back(law->dHdB(B));
      w.push_back(law->energy(B));
      x.push_back(B > B_max);
    }
    out["evaluated"] = {{"B_T", at_B_T}, {"H_A_m", H}, {"dHdB_A_mT", g}, {"w_J_m3", w}, {"extrapolated", x}};
  }
  if (legacy) {
    out["legacy"] = {{"scheme", legacy_scheme(rep)}};
    if (rep.kind == "table") out["legacy"]["object_form"] = legacy_object_form(d, material, m, *law);
  }
  return out;
}

}  // namespace axmp
