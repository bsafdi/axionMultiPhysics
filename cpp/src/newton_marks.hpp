// A static nonlinear solve that did not converge: its results are written from the state it ended at, and the top
// level, every derived output and every benchmark entry carry the status, with the first warning naming the reason.
// Internal: not installed. Shared by the axisymmetric and the 3D engines.
#pragma once

#include <string>

#include <nlohmann/json.hpp>

namespace axmp::newton {

// Marks `results` with `status` ("not_converged", or "law_out_of_range") and `reason` (static.nonlinear.reason, or
// the toroidal secant iteration's). Nothing is marked for a converged solve (the caller does not call this). A derived
// block or benchmark entry that already carries a `status` of its own (the 3D full wave's "provisional", for one)
// keeps it and is marked under `static_status`: the mark never overwrites. The full wave is marked because its
// magnetic source is the static field.
// `lead`, when given, is the text of the first warning in place of the default one.
inline void mark_not_converged(nlohmann::json& results, const std::string& reason,
                               const std::string& status = "not_converged", const std::string& lead = "") {
  auto mark = [&](nlohmann::json& block) { block[block.contains("status") ? "static_status" : "status"] = status; };
  results["status"] = status;
  for (const char* key : {"coupling", "fields", "forces", "pickup", "fullwave"}) {
    auto it = results.find(key);
    if (it != results.end() && it->is_object() && !it->empty()) mark(*it);
  }
  auto b = results.find("benchmarks");
  if (b != results.end() && b->is_array())
    for (auto& e : *b)
      if (e.is_object()) mark(e);
  nlohmann::json& w = results["warnings"];
  if (!w.is_array()) w = nlohmann::json::array();
  if (!lead.empty()) {
    w.insert(w.begin(), lead);
    return;
  }
  w.insert(w.begin(), "nonlinear static solve not converged (" + reason +
                          "): the results are written from the state it ended at (static.nonlinear.state_factor), and "
                          "the top level, every derived output (coupling, fields, forces, pickup, fullwave) and every "
                          "benchmark carry \"status\": \"" + status + "\" (a block with a status of its own, as the "
                          "3D full wave's, as \"static_status\"); static.nonlinear says why (`axmp solve` exits with "
                          "status 3). Do not use them as converged values.");
}

}  // namespace axmp::newton
