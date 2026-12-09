#include "plugin_laws.hpp"

#include <cmath>

#include "axionmultiphysics/magnetic_law_plugin.hpp"
#include "axionmultiphysics/materials.hpp"
#include "axionmultiphysics/omp_shim.hpp"
#include "axionmultiphysics/units.hpp"
#include "model_errors.hpp"

namespace axmp::plugin_laws {

using json = nlohmann::json;

bool any(const spec::Design& d) {
  for (const auto& [name, m] : d.materials)
    if (m.kind == spec::MaterialKind::Iron && m.bh.kind == "plugin") return true;
  return false;
}

void prepare(spec::Design& d, bool allow) {
  namespace E = axmp::model::msg;
  if (!any(d)) return;
  for (const auto& [name, m] : d.materials)
    if (m.kind == spec::MaterialKind::Iron && m.bh.kind == "plugin" && !allow)
      throw E::law_plugin_not_allowed(name, "/materials/" + name + "/bh");
  for (auto& [name, m] : d.materials) {
    if (m.kind != spec::MaterialKind::Iron || m.bh.kind != "plugin" || m.bh.plugin) continue;
    const std::string where = "/materials/" + name + "/bh";
    PluginLoadOptions opt;
    opt.threads = omp_get_max_threads();
    opt.sha256 = m.bh.doc.value("sha256", std::string());
    std::shared_ptr<const MagneticLaw> law;
    try {
      law = load_magnetic_law_plugin(m.bh.doc.at("library").get<std::string>(), m.bh.doc.at("parameters"), opt);
    } catch (const Error& e) {
      throw Error(e.message(), where, e.hint(), e.code(), e.details());
    }
    // what the engines cannot use yet, the deepest first: a tangent without an energy merit, law state, then a law that
    // is not isotropic
    const json det = law->report().details;
    if (!law->symmetric_tangent())
      throw E::law_plugin_feature_not_implemented(name, "symmetric_tangent", "declares a tangent that is not symmetric", where);
    if (det.value("state_size", 0L) > 0)
      throw E::law_plugin_feature_not_implemented(name, "state_size", "declares law state", where);
    if (!law->isotropic())
      throw E::law_plugin_feature_not_implemented(name, "isotropic", "is not isotropic", where);
    const double mu_r_initial = 1.0 / (units::mu0 * law->isotropic()->nu0());
    if (std::isfinite(m.bh.plugin_mu_r)) {
      const double rel = std::fabs(m.bh.plugin_mu_r / mu_r_initial - 1.0);
      if (!(rel <= 0.1))
        throw E::law_plugin_initial_slope_mismatch(m.bh.plugin_mu_r, mu_r_initial, rel, "/materials/" + name + "/mu_r");
    }
    m.mu_r = mu_r_initial;
    m.bh.data_end_T = law->range().B_max_T;
    // the saturation polarization the small-signal model and the scene read: the loaded law's, on its sample
    if (det.contains("J_saturation_T")) m.bh.summary["J_saturation_T"] = det.at("J_saturation_T");
    m.bh.plugin = law;
  }
}

void refuse_route(const spec::Design& d, const std::string& route) {
  for (const auto& [name, m] : d.materials)
    if (m.kind == spec::MaterialKind::Iron && m.bh.kind == "plugin")
      throw Error("the material '" + name + "' has a magnetic-law plug-in, which " + route + " does not load",
                  "/materials/" + name + "/bh",
                  "Plug-in laws are solved by the static engines (axisymmetric and 3D designs) with `axmp solve "
                  "--allow-plugins` or Design.solve(allow_plugins=True); give this material a built-in law here.",
                  model::codes::law_plugin_not_allowed, json{{"material", name}, {"route", route}}.dump());
}

json results(const spec::Design& d) {
  json out = json::array();
  for (const auto& [name, m] : d.materials) {
    if (m.kind != spec::MaterialKind::Iron || !m.bh.plugin) continue;
    json e = {{"material", name}};
    const json det = m.bh.plugin->report().details;
    for (auto it = det.begin(); it != det.end(); ++it) e[it.key()] = it.value();
    out.push_back(std::move(e));
  }
  return out.empty() ? json(nullptr) : out;
}

}  // namespace axmp::plugin_laws
