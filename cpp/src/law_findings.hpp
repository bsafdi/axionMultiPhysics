// What the converged static state says about the continuation of a material's object-form B-H law (a tabulated
// magnetization with an explicit rule beyond its data): the finding law.extrapolated and, for a law declared
// out_of_range "error", the decision to mark the results law_out_of_range. Internal: not installed. Shared by the
// axisymmetric and the 3D engines, which call it once at the final state, from the counts of the final pass (the
// quadrature points whose |B_tot| exceeds the law's data end, per region), already reduced over the ranks in 3D, so
// that the decision is the same on every rank. Nothing is decided during the iterations.
#pragma once

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "axionmultiphysics/spec.hpp"

namespace axmp::law_report {

// The final pass of one region: quadrature points beyond the law's data end, and the largest |B| there.
struct RegionCount {
  std::string region;
  long points = 0;
  double B_max_T = 0.0;
};

struct Outcome {
  std::vector<spec::EmFinding> findings;  // one per object-law material with points beyond its data, by material name
  std::string lead;                       // non-empty: a material declared out_of_range "error" has a finding; the
                                          // first warning of the marked results (names the material or materials)
};

// The counts of a record's "regions" object ({region: {"extrapolated_points", "B_max_T", ...}}), the form of
// static.nonlinear.regions.
std::vector<RegionCount> counts_from_record(const nlohmann::json& regions);

// The findings of the converged state of one problem ("poloidal", "toroidal" or "3d"). Only materials of kind
// soft_magnetic with an object law are considered: a legacy table or a knee never reports.
Outcome converged_state(const spec::Design& d, const std::string& problem, const std::vector<RegionCount>& counts);

}  // namespace axmp::law_report
