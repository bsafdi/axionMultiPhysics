#pragma once
// Adaptive mesh refinement bookkeeping shared by the axisymmetric and the 3D engine (mesh.adapt).
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace axmp {

// One history row of an adaptive cycle: mesh size, Psi, L_p, W_mag, the estimated relative error and, when the
// results carry pickup.losses, every surface's loss factor Gamma and, for surfaces with rf data, R_eff at f_min.
// W_mag_J is null in the row when it is null in the results (a stored energy that is not defined); the row then holds
// static.poloidal.reaction_secant_form_J too, when the results have it.
nlohmann::json adapt_row(int cycle, long elements, long dofs, const nlohmann::json& results, double estimated_error);

// Largest relative change between two rows over the watched quantities (mesh.adapt.watch: Psi, L_p, W_mag, Gamma).
// "Gamma" compares the losses R_eff of the surfaces with rf data if there are any, else every surface's Gamma, over
// the surfaces holding at least 1 % of the total (a negligible share cannot hold the loop). Infinity (never
// converged) when a watched value is missing or not finite, or a surface appeared. A quantity that is null in either
// row (W_mag of a stored energy that is not defined) is skipped: it contributes no change. "reaction_secant_form"
// watches reaction_secant_form_J. With `reason` given, infinity too when no watched quantity is nonzero and finite in
// both rows (nothing to converge), and `reason` says so; without it such rows give the largest change as computed (0).
double adapt_change(const nlohmann::json& previous, const nlohmann::json& row, const std::vector<std::string>& watch,
                    std::string* reason = nullptr);

}  // namespace axmp
