// The findings sink of electromagnetic designs, spec::Design::findings, and its writers (interface-design.md 14.1,
// 14.2; docs/design_format.md, results key `findings`):
//   1. every electromagnetic design of the source tree (examples/, benchmarks/designs/, tests/g0/designs/) and a few
//      written here (iron with the knee law, a uniform and a grid background) parses with no finding: no existing
//      design gains one;
//   2. one finding as JSON is the error object of 14.1 with its kind: "kind", "error", "where", "hint", and "code" and
//      "details" exactly when the error has them (error_json's rules: details only for a JSON object);
//   3. write_findings() adds "findings" (the list, in order) only when there is one, and leaves the object untouched,
//      byte for byte, when there is none;
//   4. validate_json(): the `axmp validate` text and the Design.validate() dictionary of main for an electromagnetic
//      design, with "findings" added only when there are findings;
//   5. resolved_geometry() (`axmp resolve`, `_core.resolve`): "findings" only when there are findings, nothing else
//      changed;
//   6. results of a solve (results.json): the axisymmetric engine (a saturating iron core, the Newton path) and, in an
//      MPI build, the 3D engine write the design's findings, and nothing when there are none;
//   7. append_finding() lists `deferred` and `warning` findings, in order, and refuses `error` and `unavailable` ones
//      (refusals are thrown, never listed) as an internal error that leaves the list unchanged.
// The findings of 2-6 are put into a parsed design here, through append_finding.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "axionmultiphysics/core.hpp"
#include "axionmultiphysics/model.hpp"
#include "axionmultiphysics/spec.hpp"
#ifndef AXMP_NO_MPI
#include "axionmultiphysics/model3d.hpp"
#include "mfem.hpp"
#endif

using json = nlohmann::json;
using axmp::Error;
using axmp::spec::EmFinding;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
  }
}

std::string source_dir() {
#ifdef AXMP_SOURCE_DIR
  return AXMP_SOURCE_DIR;
#else
  return ".";
#endif
}

json read_json(const std::filesystem::path& p) {
  std::ifstream f(p);
  return json::parse(f);
}

// The three findings used below: a warning with a code and details, a warning with neither, a deferred finding whose
// details are not a JSON object (so they are not written). Only these two kinds are ever listed (append_finding).
std::vector<EmFinding> sample_findings() {
  std::vector<EmFinding> f;
  f.push_back(EmFinding{EmFinding::Kind::warning,
                        Error("a magnetic region crosses the edge of the grid background", "/regions/1",
                              "Extend the grid beyond the region.", "background.example_finding",
                              R"({"sheet_A_m": 12.5, "region": "core"})")});
  f.push_back(EmFinding{EmFinding::Kind::warning, Error("a finding without a code")});
  f.push_back(EmFinding{EmFinding::Kind::deferred, Error("checked when the mesh is built", "/mesh", "", "", "[1, 2]")});
  return f;
}
const json kSampleJson = json::parse(R"([
  {"kind": "warning", "error": "a magnetic region crosses the edge of the grid background", "where": "/regions/1",
   "hint": "Extend the grid beyond the region.", "code": "background.example_finding",
   "details": {"sheet_A_m": 12.5, "region": "core"}},
  {"kind": "warning", "error": "a finding without a code", "where": "", "hint": ""},
  {"kind": "deferred", "error": "checked when the mesh is built", "where": "/mesh", "hint": ""}
])");

json core_doc(bool background) {
  json d = {{"schema", "axionmultiphysics.design/1"},
            {"name", "findings_iron_core"},
            {"regions", json::array({{{"name", "coil"}, {"shape", {{"rect", {{"r", {0.5, 0.6}}, {"z", {-0.2, 0.2}}}}}}, {"material", "winding"}},
                                     {{"name", "core"}, {"shape", {{"rect", {{"r", {0.0, 0.4}}, {"z", {-0.3, 0.3}}}}}}, {"material", "iron_knee"}}})},
            {"windings", json::array({{{"name", "w"}, {"region", "coil"}, {"type", "azimuthal"}, {"ampere_turns", 3e6}}})},
            {"mesh", {{"order", 1}, {"size", 0.08}, {"surface_size", 0.04}}}};
  if (background) d["background"] = {{"type", "uniform"}, {"Bz", 0.1}};
  return d;
}

json grid_doc() {
  json d = {{"schema", "axionmultiphysics.design/1"},
            {"name", "findings_grid_background"},
            {"regions", json::array({{{"name", "shield"}, {"shape", {{"rect", {{"r", {0.2, 0.25}}, {"z", {-0.3, 0.3}}}}}}, {"material", "superconductor"}}})},
            {"superconductors", json::array({{{"body", "shield"}}})}};
  json r = json::array(), z = json::array(), br = json::array(), bz = json::array();
  for (int i = 0; i < 5; ++i) r.push_back(0.25 * i);
  for (int j = 0; j < 5; ++j) z.push_back(-0.5 + 0.25 * j);
  for (int j = 0; j < 5; ++j)
    for (int i = 0; i < 5; ++i) {
      br.push_back(0.0);
      bz.push_back(0.2);
    }
  d["background"] = {{"type", "grid"}, {"r", r}, {"z", z}, {"Br", br}, {"Bz_grid", bz}};
  return d;
}

void put_sample_findings(axmp::spec::Design& d) {
  for (EmFinding& f : sample_findings()) axmp::spec::append_finding(d, std::move(f));
}

void test_no_existing_design_has_a_finding() {
  int n = 0;
  for (const char* dir : {"examples", "benchmarks/designs", "tests/g0/designs"}) {
    const std::filesystem::path root = std::filesystem::path(source_dir()) / dir;
    if (!std::filesystem::exists(root)) continue;
    for (const auto& e : std::filesystem::recursive_directory_iterator(root)) {
      if (!e.is_regular_file() || e.path().extension() != ".json") continue;
      json doc;
      try {
        doc = read_json(e.path());
      } catch (const std::exception&) {
        continue;
      }
      if (!doc.is_object() || doc.value("schema", "") != "axionmultiphysics.design/1" || doc.contains("physics")) continue;
      try {
        const axmp::spec::Design d = axmp::spec::parse_design(doc);
        check(d.findings.empty(), "no finding for the existing design " + e.path().string());
        ++n;
      } catch (const Error& err) {
        check(false, "an existing design no longer parses: " + e.path().string() + ": " + err.what());
      }
    }
  }
  check(n >= 10, "the source tree's electromagnetic designs were found (" + std::to_string(n) + ")");
  for (const json& doc : {core_doc(false), core_doc(true), grid_doc()})
    check(axmp::spec::parse_design(doc).findings.empty(), "no finding for " + doc.value("name", "") +
                                                              (doc.contains("background") ? " with a background" : ""));
}

void test_finding_json() {
  const std::vector<EmFinding> f = sample_findings();
  for (size_t i = 0; i < f.size(); ++i)
    check(axmp::spec::finding_json(f[i]) == kSampleJson[i],
          "finding_json of finding " + std::to_string(i) + ": " + axmp::spec::finding_json(f[i]).dump());
  const char* kinds[] = {"error", "unavailable", "deferred", "warning"};
  const EmFinding::Kind k[] = {EmFinding::Kind::error, EmFinding::Kind::unavailable, EmFinding::Kind::deferred,
                               EmFinding::Kind::warning};
  for (int i = 0; i < 4; ++i)
    check(axmp::spec::finding_json(EmFinding{k[i], Error("x")}).value("kind", "") == kinds[i],
          std::string("the kind is written as \"") + kinds[i] + "\"");
}

void test_write_findings() {
  json out = {{"ok", true}, {"name", "n"}, {"z", {1, 2}}};
  const std::string before = out.dump(2);
  axmp::spec::write_findings(out, {});
  check(out.dump(2) == before, "no findings: the object is untouched, byte for byte");
  check(!out.contains("findings"), "no findings: no \"findings\" key (not an empty list)");
  axmp::spec::write_findings(out, sample_findings());
  check(out.contains("findings") && out["findings"] == kSampleJson, "findings: the list, in order");
  json rest = out;
  rest.erase("findings");
  check(rest.dump(2) == before, "findings: the other keys are untouched");
}

void test_validate_and_resolve() {
  for (const json& doc : {core_doc(false), core_doc(true), grid_doc()}) {
    axmp::spec::Design d = axmp::spec::parse_design(doc);
    const std::string name = d.name;
    // main's outputs, verbatim (cpp/apps/axmp.cpp and cpp/python/bindings.cpp)
    const json cli = {{"ok", true}, {"name", d.name}, {"regions", d.regions.size()}, {"curves", d.curves.size()},
                      {"windings", d.windings.size()}};
    const json py = {{"ok", true}, {"name", d.name}, {"parameters", d.parameters}};
    check(axmp::spec::validate_json(d, true).dump(2) == cli.dump(2), name + ": `axmp validate` text unchanged");
    check(axmp::spec::validate_json(d, false).dump() == py.dump(), name + ": Design.validate() dictionary unchanged");
    const json geo = axmp::spec::resolved_geometry(d);
    check(!geo.contains("findings"), name + ": resolve has no \"findings\" key");
    put_sample_findings(d);
    json cli2 = cli, py2 = py, geo2 = geo;
    cli2["findings"] = kSampleJson;
    py2["findings"] = kSampleJson;
    geo2["findings"] = kSampleJson;
    check(axmp::spec::validate_json(d, true) == cli2, name + ": `axmp validate` lists the findings");
    check(axmp::spec::validate_json(d, false) == py2, name + ": Design.validate() lists the findings");
    check(axmp::spec::resolved_geometry(d) == geo2, name + ": resolve lists the findings and changes nothing else");
  }
}

void test_axisymmetric_results() {
  axmp::SolveOptions o;
  o.verbose = 0;
  o.workdir = "test_em_findings_run";
  // the core with its coil far enough away that nothing squeezes the core's force layer: a solve without findings
  json far = core_doc(false);
  far["regions"][0]["shape"]["rect"]["r"] = {0.9, 1.0};
  {
    axmp::AxiModel m(axmp::spec::parse_design(far));
    m.run(o);
    check(!m.results().contains("findings"), "axisymmetric results: no \"findings\" key without findings");
    check(m.results().contains("static") && m.results().contains("warnings"), "axisymmetric results: the solve ran");
  }
  {
    axmp::spec::Design d = axmp::spec::parse_design(far);
    put_sample_findings(d);
    axmp::AxiModel m(d);
    m.run(o);
    check(m.results().contains("findings") && m.results()["findings"] == kSampleJson,
          "axisymmetric results: the design's findings, in order");
  }
  // the coil 0.1 m from the core squeezes the core's force layer below two elements: the solve's own finding (kind
  // info, forces.layer_squeezed) follows the design's
  axmp::spec::Design d = axmp::spec::parse_design(core_doc(false));
  put_sample_findings(d);
  axmp::AxiModel m(d);
  m.run(o);
  const json& got = m.results().value("findings", json::array());
  bool order = got.size() == kSampleJson.size() + 1;
  for (size_t i = 0; order && i < kSampleJson.size(); ++i) order = got[i] == kSampleJson[i];
  check(order && got.back().value("code", "") == "forces.layer_squeezed" && got.back().value("kind", "") == "info",
        "axisymmetric results: the design's findings, then the solve's (an info finding), in order: " + got.dump());
}

void test_append_finding() {
  axmp::spec::Design d = axmp::spec::parse_design(core_doc(false));
  check(d.findings.empty(), "append_finding: the design starts without findings");
  put_sample_findings(d);
  json listed = json::array();
  for (const EmFinding& f : d.findings) listed.push_back(axmp::spec::finding_json(f));
  check(listed == kSampleJson, "append_finding: deferred and warning findings are listed, in order");
  for (const EmFinding::Kind k : {EmFinding::Kind::error, EmFinding::Kind::unavailable}) {
    const std::string name = k == EmFinding::Kind::error ? "error" : "unavailable";
    bool refused = false;
    try {
      axmp::spec::append_finding(d, EmFinding{k, Error("a refusal", "/regions/0", "", "background.example_refusal")});
    } catch (const Error& e) {
      const std::string what = e.message();
      refused = what.rfind("internal: ", 0) == 0 && what.find("\"" + name + "\"") != std::string::npos &&
                what.find("background.example_refusal") != std::string::npos;
    }
    check(refused, "append_finding: a finding of kind \"" + name + "\" is refused as an internal error naming it");
    check(d.findings.size() == kSampleJson.size(), "append_finding: a refused finding leaves the list unchanged");
  }
}

#ifndef AXMP_NO_MPI
void test_3d_results() {
  json doc = {{"schema", "axionmultiphysics.design/1"},
              {"name", "findings_ring3d"},
              {"symmetry", "3d"},
              {"regions", json::array({{{"name", "coil"},
                                        {"solid", {{"revolve", {{"profile", {{"rect", {{"r", {0.5, 0.6}}, {"z", {-0.1, 0.1}}}}}}}}}},
                                        {"material", "winding"}}})},
              {"windings", json::array({{{"name", "w"}, {"region", "coil"}, {"type", "azimuthal"}, {"ampere_turns", 1e4}}})},
              {"mesh", {{"size", 0.2}, {"surface_size", 0.08}, {"order", 1}}}};
  axmp::SolveOptions o;
  o.verbose = 0;
  o.workdir = "test_em_findings_run3d";
  axmp::spec::Design d = axmp::spec::parse_design(doc);
  {
    axmp::Model3D m(d);
    m.run(o);
    check(!m.results().contains("findings"), "3D results: no \"findings\" key without findings");
  }
  put_sample_findings(d);
  axmp::Model3D m(d);
  m.run(o);
  check(m.results().contains("findings") && m.results()["findings"] == kSampleJson, "3D results: the design's findings, in order");
}
#endif

}  // namespace

int main(int argc, char** argv) {
#ifndef AXMP_NO_MPI
  mfem::Mpi::Init(argc, argv);
#else
  (void)argc;
  (void)argv;
#endif
  try {
    test_no_existing_design_has_a_finding();
    test_finding_json();
    test_write_findings();
    test_validate_and_resolve();
    test_axisymmetric_results();
    test_append_finding();
#ifndef AXMP_NO_MPI
    test_3d_results();
#else
    std::printf("no 3D engine in this build: the 3D results are not checked here\n");
#endif
  } catch (const std::exception& e) {
    std::printf("FAIL: exception: %s\n", e.what());
    ++failures;
  }
  std::printf("EM findings: %d failed\n", failures);
  return failures == 0 ? 0 : 1;
}
