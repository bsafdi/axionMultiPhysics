// The magnetic-law plug-ins of a solve: loaded by each engine's setup, before meshing (axionmultiphysics/
// magnetic_law_plugin.hpp is the loader). Internal: not installed.
#pragma once

#include <nlohmann/json.hpp>

#include "axionmultiphysics/spec.hpp"

namespace axmp::plugin_laws {

// Whether some material of kind soft_magnetic has a plug-in law.
bool any(const spec::Design& d);

// For each material of kind soft_magnetic with a plug-in law, in order: refuses the solve unless `allow`
// (law.plugin_not_allowed at the law); loads it with the solve's OpenMP thread count (a refusal, law.plugin_refused, is
// raised at the law); refuses a law the engines cannot use yet (route.not_implemented at the law, details.feature:
// isotropic, symmetric_tangent, state_size); checks a material-level mu_r beside it (more than 10 % from the law's
// initial relative permeability: law.initial_slope_mismatch) and sets Material::mu_r to the law's, 1/(mu0 nu0); records
// the law in bh.plugin and its data end in bh.data_end_T. A design without plug-in laws is not touched.
void prepare(spec::Design& d, bool allow);

// For a route that does not load plug-ins (it would take the material's mu_r, which only the loaded law decides): refuses
// a design with a plug-in law, law.plugin_not_allowed at the first such law. `route` names the solver in the message.
void refuse_route(const spec::Design& d, const std::string& route);

// results.plugins: one entry per material with a loaded plug-in law, {"material": name, ...the law's report details};
// null when there is none (the key is then not written).
nlohmann::json results(const spec::Design& d);

}  // namespace axmp::plugin_laws
