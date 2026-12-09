#include "law_findings.hpp"

#include <algorithm>
#include <map>
#include <set>

#include "model_errors.hpp"

namespace axmp::law_report {

std::vector<RegionCount> counts_from_record(const nlohmann::json& regions) {
  std::vector<RegionCount> out;
  if (!regions.is_object()) return out;
  for (auto it = regions.begin(); it != regions.end(); ++it) {
    RegionCount c;
    c.region = it.key();
    c.points = it.value().value("extrapolated_points", 0L);
    c.B_max_T = it.value().value("B_max_T", 0.0);
    out.push_back(c);
  }
  return out;
}

namespace {
std::string quoted(const std::vector<std::string>& names) {
  std::string s;
  for (size_t i = 0; i < names.size(); ++i)
    s += (i == 0 ? "" : (i + 1 == names.size() ? " and " : ", ")) + ("'" + names[i] + "'");
  return s;
}
}  // namespace

Outcome converged_state(const spec::Design& d, const std::string& problem, const std::vector<RegionCount>& counts) {
  namespace msg = axmp::model::msg;
  struct Use {
    long points = 0;
    double B_max = 0.0;
    std::set<std::string> regions;
  };
  std::map<std::string, Use> by_material;
  for (const RegionCount& c : counts) {
    if (c.points <= 0) continue;
    auto r = std::find_if(d.regions.begin(), d.regions.end(), [&](const spec::Region& g) { return g.name == c.region; });
    if (r == d.regions.end()) continue;
    auto m = d.materials.find(r->material);
    if (m == d.materials.end() || m->second.kind != spec::MaterialKind::Iron || !m->second.bh.object) continue;
    Use& u = by_material[r->material];
    u.points += c.points;
    u.B_max = std::max(u.B_max, c.B_max_T);
    u.regions.insert(c.region);
  }
  Outcome out;
  std::vector<std::string> errors;
  for (const auto& [name, u] : by_material) {
    const spec::BHCurve& bh = d.materials.at(name).bh;
    const std::vector<std::string> regions(u.regions.begin(), u.regions.end());
    spec::EmFinding f;
    f.kind = spec::EmFinding::Kind::warning;
    f.error = msg::magnetic_extrapolated(
        name, quoted(regions), u.points, u.B_max, bh.data_end_T,
        {{"material", name}, {"problem", problem}, {"regions", regions}, {"points", u.points}, {"B_max_T", u.B_max},
         {"B_data_max_T", bh.data_end_T}, {"out_of_range", bh.out_of_range}},
        "/materials/" + name + "/bh");
    out.findings.push_back(std::move(f));
    if (bh.out_of_range == "error") errors.push_back(name);
  }
  if (!errors.empty())
    out.lead = "nonlinear static solve: the converged field is outside the data of a B-H table declared out_of_range \"error\" "
               "(law_out_of_range): material " + quoted(errors) +
               ". The results are written from this converged state and marked (status \"law_out_of_range\"; `axmp solve` exits "
               "with status 3); extend the table or choose another continuation.";
  return out;
}

}  // namespace axmp::law_report
