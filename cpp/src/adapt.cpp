#include "axionmultiphysics/adapt.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

namespace axmp {

using json = nlohmann::json;

json adapt_row(int cycle, long elements, long dofs, const json& results, double estimated_error) {
  const json c = results.value("coupling", json::object());
  // W_mag_J present and null: the stored energy is not defined (a background field with a nonlinear law); the row
  // keeps the null, never a number
  const bool no_energy = c.contains("W_mag_J") && c["W_mag_J"].is_null();
  json row = {{"cycle", cycle}, {"elements", elements}, {"dofs", dofs},
              {"Psi_SI_H_T_m2", c.value("Psi_SI_H_T_m2", 0.0)}, {"L_p_H", c.value("L_p_H", 0.0)},
              {"W_mag_J", no_energy ? json(nullptr) : json(c.value("W_mag_J", 0.0))},
              {"estimated_relative_error", estimated_error}};
  // with a background and a nonlinear law the reaction's secant form stands for the energy (static.poloidal)
  const json st = results.value("static", json::object());
  if (st.contains("poloidal") && st["poloidal"].contains("reaction_secant_form_J"))
    row["reaction_secant_form_J"] = st["poloidal"]["reaction_secant_form_J"];
  // the pickup's surface-loss factors (pickup.losses), and the losses R_eff at f_min of the surfaces with rf data
  // (with magnetoresistance R_eff uses Gamma_magnetoresistance), so that R_eff and Q can be followed and watched too
  const json pickup = results.value("pickup", json::object());
  if (pickup.contains("losses") && pickup["losses"].contains("surfaces")) {
    json gamma = json::object();
    json loss = json::object();
    for (auto& [surface, v] : pickup["losses"]["surfaces"].items()) {
      gamma[surface] = v.value("Gamma", 0.0);
      if (v.contains("R_eff_ohm")) loss[surface] = v["R_eff_ohm"].value("f_min", 0.0);
    }
    row["Gamma"] = gamma;
    if (!loss.empty()) row["R_eff_ohm"] = loss;
  }
  return row;
}

double adapt_change(const json& previous, const json& row, const std::vector<std::string>& watch, std::string* reason) {
  auto rel = [](double before, double now) { return now != 0.0 ? std::fabs(now - before) / std::fabs(now) : 0.0; };
  const double never = std::numeric_limits<double>::infinity();
  double change = 0;
  bool any = false;  // a watched quantity is nonzero and finite in both rows (else nothing converges)
  for (const std::string& w : watch) {
    if (w == "Gamma") {
      // the losses R_eff of the surfaces with rf data when there are any (they set Q), else every surface's Gamma
      const char* key = row.contains("R_eff_ohm") ? "R_eff_ohm" : "Gamma";
      if (!row.contains(key) || !previous.contains(key) || row[key].empty()) return never;  // nothing to converge
      double total = 0;
      for (auto& [surface, g] : row[key].items()) total += g.get<double>();
      if (!std::isfinite(total) || !(total > 0)) return never;
      for (auto& [surface, g] : row[key].items()) {
        const double now = g.get<double>();
        if (now < 0.01 * total) continue;   // a negligible share of the loss cannot hold the loop
        if (!previous[key].contains(surface)) return never;   // a surface that appeared
        const double c = rel(previous[key][surface].get<double>(), now);
        if (!std::isfinite(c)) return never;   // a non-finite previous value (std::max would drop the NaN)
        change = std::max(change, c);
        any = true;
      }
      continue;
    }
    const char* key = w == "Psi"                    ? "Psi_SI_H_T_m2"
                      : w == "L_p"                  ? "L_p_H"
                      : w == "reaction_secant_form" ? "reaction_secant_form_J"
                                                    : "W_mag_J";
    // a quantity that is not defined (null) in either row contributes no change
    if ((previous.contains(key) && previous[key].is_null()) || (row.contains(key) && row[key].is_null())) continue;
    const double before = previous.value(key, 0.0), now = row.value(key, 0.0);
    const double c = rel(before, now);
    if (!std::isfinite(c)) return never;
    change = std::max(change, c);
    any = any || (before != 0.0 && now != 0.0 && std::isfinite(before) && std::isfinite(now));
  }
  // nothing to converge: reported (infinity, with the reason) only to a caller that asks for the reason; for the others
  // the largest change stays what it was (0 when every watched quantity is 0)
  if (!any && reason) {
    std::string names;
    for (size_t i = 0; i < watch.size(); ++i) names += (i ? ", " : "") + watch[i];
    *reason = "nothing to converge: none of the watched quantities (" + names + ") is nonzero and finite in both cycles";
    return never;
  }
  return change;
}

}  // namespace axmp
