// Unit test of the adaptive loop's row and stopping test (cpp/src/adapt.cpp) when the stored energy is not defined:
// with a background field and a nonlinear magnetic law both static engines write coupling.W_mag_J as null
// (docs/design_format.md, "Nonlinear iron in a background field"). The row keeps the key, present and null; the stopping test skips a null W_mag instead
// of reading it (nlohmann's value() throws on a null) or taking it as zero. Rows whose energy is defined are unchanged.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "axionmultiphysics/adapt.hpp"

using json = nlohmann::json;

static int failures = 0;

static void check(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
  }
}

static bool near(double a, double b) { return std::fabs(a - b) <= 1e-14 * std::max(1.0, std::fabs(b)); }

// the results document of a solve whose energy is not defined (W_mag_J null), or defined (a number)
static json results(double L, double psi, const json& W) {
  return {{"coupling", {{"L_p_H", L}, {"Psi_SI_H_T_m2", psi}, {"W_mag_J", W}, {"g_factor", nullptr}}}};
}

int main() {
  const std::vector<std::string> dflt = {"Psi", "L_p", "W_mag"};
  const std::vector<std::string> two = {"Psi", "L_p"};
  try {
    // the row: W_mag_J present and null, the other quantities as before
    const json r0 = axmp::adapt_row(0, 100, 200, results(1.0, 2.0, nullptr), 0.1);
    check(r0.contains("W_mag_J") && r0["W_mag_J"].is_null(), "row: W_mag_J present and null");
    check(near(r0.value("L_p_H", 0.0), 1.0) && near(r0.value("Psi_SI_H_T_m2", 0.0), 2.0), "row: L_p and Psi kept");
    check(r0["cycle"] == 0 && r0["elements"] == 100 && r0["dofs"] == 200, "row: cycle, elements, dofs");
    const json r1 = axmp::adapt_row(1, 400, 800, results(1.01, 2.0, nullptr), 0.05);
    // the stopping test skips the null: the change is that of Psi and L_p, whatever the watch list says
    check(near(axmp::adapt_change(r0, r1, dflt), 0.01 / 1.01), "change with a null W_mag in both rows");
    check(near(axmp::adapt_change(r0, r1, two), 0.01 / 1.01), "change without W_mag in the watch list");
    // a null in one row only (a design's energy is either defined or not; both rows of one loop agree): skipped too
    const json r1d = axmp::adapt_row(1, 400, 800, results(1.01, 2.0, 5.0), 0.05);
    check(near(axmp::adapt_change(r0, r1d, dflt), 0.01 / 1.01), "a null in the previous row is skipped");
    check(near(axmp::adapt_change(r1d, r1, dflt), 0.0), "a null in the current row is skipped");
    check(std::isfinite(axmp::adapt_change(r0, r1, dflt)), "the change is finite");
    // the reaction's secant form (static.poloidal) stands for the energy: the row carries it, "reaction_secant_form"
    // watches it
    auto with_secant = [](double L, double psi, double s) {
      json r = results(L, psi, nullptr);
      r["static"] = {{"poloidal", {{"energy_J", nullptr}, {"reaction_secant_form_J", s}}}};
      return r;
    };
    const std::vector<std::string> secant = {"Psi", "L_p", "reaction_secant_form"};
    const json s0 = axmp::adapt_row(0, 100, 200, with_secant(0.0, 0.0, 10.0), 0.1);
    const json s1 = axmp::adapt_row(1, 400, 800, with_secant(0.0, 0.0, 10.5), 0.05);
    check(s0.contains("reaction_secant_form_J") && near(s0["reaction_secant_form_J"].get<double>(), 10.0),
          "row: reaction_secant_form_J carried from static.poloidal");
    check(!r0.contains("reaction_secant_form_J"), "row: no reaction_secant_form_J when the results have none");
    check(near(axmp::adapt_change(s0, s1, secant), 0.5 / 10.5), "the secant form is watched");
    // nothing nonzero to watch (no pickup: Psi = L_p = 0, W_mag null): nothing converges, and the reason says so
    std::string why;
    check(std::isinf(axmp::adapt_change(s0, s1, two, &why)), "only zeros watched: never converged");
    check(why.find("nothing to converge") != std::string::npos, "the reason says there is nothing to converge");
    why.clear();
    check(std::isinf(axmp::adapt_change(s0, s1, dflt, &why)) && !why.empty(),
          "zeros and a null W_mag watched: never converged");
    // without a reason asked (every design whose energy is defined) the stopping test is the one it was: 0
    check(axmp::adapt_change(s0, s1, two) == 0.0, "no reason asked: zeros give a change of 0, as before");
    // rows whose energy is defined: as before (the largest relative change, W_mag included)
    const json a = axmp::adapt_row(0, 100, 200, results(1.0, 2.0, 3.0), 0.1);
    const json b = axmp::adapt_row(1, 400, 800, results(1.01, 2.0, 3.06), 0.05);
    check(a["W_mag_J"].is_number() && near(a["W_mag_J"].get<double>(), 3.0), "defined energy: W_mag_J kept");
    check(near(axmp::adapt_change(a, b, dflt), 0.06 / 3.06), "defined energy: W_mag watched");
  } catch (const std::exception& e) {
    std::printf("FAIL: exception %s\n", e.what());
    ++failures;
  }
  if (failures) {
    std::printf("%d check(s) failed\n", failures);
    return 1;
  }
  std::puts("adaptive row and stopping test with an undefined energy: passed");
  return 0;
}
