// Loading a magnetic-law plug-in (the C interface axionmultiphysics/magnetic_law_plugin.h) as a MagneticLaw.
//
// The loader is the only place that opens a plug-in library. It checks the library before it opens it (the pinned
// SHA-256), reads the descriptor (copied at the boundary, never past the size the plug-in states), creates one instance
// from the design's parameters, and tests the law on a fixed sample before any engine evaluates it: finite values, H(0)
// and w(0), the agreement of the scalar and vector entries of an isotropic law, the tangent against differences of H,
// the symmetry of a tangent declared symmetric, the energy against differences of w, the admissibility 0 < dH/dB <=
// 1/mu0 in every direction, and the thread-safety declaration (with a concurrent pass for a law that declares it).
// Engines call it from their setup, before meshing, only for a solve with plug-ins enabled.
#pragma once

#include <memory>
#include <string>

#include <nlohmann/json.hpp>

#include "axionmultiphysics/materials.hpp"

namespace axmp {

// How a plug-in is loaded.
struct PluginLoadOptions {
  int threads = 0;     // the OpenMP threads the solve may use; 0: omp_get_max_threads() (1 in a build without OpenMP)
  std::string sha256;  // when not empty: the library file's SHA-256 (64 lowercase hex digits) must equal it
};

// Loads the library, reads its descriptor, creates the law from `parameters` (a JSON object: passed whole as JSON text,
// its numbers also as names and values) and runs the load-time checks on the sample. Returns the law: an isotropic plug-in
// is a BHLaw (isotropic() is the law itself; its vector form is BHLaw's composition), any other a MagneticLaw whose
// isotropic() is null. The law keeps its library loaded and its instance alive; both are released with the last copy of
// the pointer. Throws axmp::Error with code "law.plugin_refused" and details, a JSON object with "check" (the failed
// step: open, sha256, entry, descriptor, descriptor_size, abi_version, declarations, reserved, create, range, finite,
// zero, isotropic_consistency, tangent, symmetry, energy, admissibility, thread_safety), "library" (the absolute path),
// "law" (the descriptor's name, or null before it is read) and the measured defect; a refused library is closed and
// its instance destroyed before the error propagates. `where` is empty: the caller names the design's law.
std::shared_ptr<const MagneticLaw> load_magnetic_law_plugin(const std::string& library, const nlohmann::json& parameters,
                                                            const PluginLoadOptions& options = {});

// The SHA-256 of a file's bytes, as 64 lowercase hexadecimal digits. Throws axmp::Error (no code) when the file cannot
// be read.
std::string file_sha256(const std::string& path);

}  // namespace axmp
