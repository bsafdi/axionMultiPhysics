// The loader of magnetic-law plug-ins (axionmultiphysics/magnetic_law_plugin.hpp) and the two laws it makes: an
// isotropic plug-in as a BHLaw (its scalar entry is the law; the vector form is BHLaw's composition, so every consumer of
// the built-in isotropic laws uses it unchanged), any other as a MagneticLaw through its vector entry.
//
// The boundary: the host never passes its own C++ objects to the plug-in. It copies the descriptor into a zeroed
// version-1 struct (never past the size the plug-in states), and builds a fresh version-1 context and point for every
// call. A failure status of an evaluation is NaN in every part asked for, so that the engines' checks of non-finite
// values see it.
#include "axionmultiphysics/magnetic_law_plugin.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <chrono>
#include <map>
#include <mutex>

#include "axionmultiphysics/core.hpp"
#include "axionmultiphysics/magnetic_law_plugin.h"
#include "axionmultiphysics/omp_shim.hpp"
#include "axionmultiphysics/units.hpp"
#include "model_errors.hpp"

namespace axmp {

static_assert(AXMP_LAW_WANT_H == LawWant::H && AXMP_LAW_WANT_TANGENT == LawWant::tangent &&
                  AXMP_LAW_WANT_ENERGY == LawWant::energy && AXMP_LAW_WANT_ALL == LawWant::all,
              "one meaning of the want mask on both sides of the boundary");

using json = nlohmann::json;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kEps = std::numeric_limits<double>::epsilon();

// ------------------------------------------------------------------------------------------------------ SHA-256
// FIPS 180-4.
class Sha256 {
 public:
  void update(const unsigned char* p, size_t n) {
    bits_ += static_cast<std::uint64_t>(n) * 8u;
    while (n > 0) {
      const size_t k = std::min(n, sizeof buf_ - fill_);
      std::memcpy(buf_ + fill_, p, k);
      fill_ += k;
      p += k;
      n -= k;
      if (fill_ == sizeof buf_) {
        block(buf_);
        fill_ = 0;
      }
    }
  }
  std::string hex() {
    const std::uint64_t bits = bits_;
    buf_[fill_++] = 0x80;
    if (fill_ > 56) {
      while (fill_ < 64) buf_[fill_++] = 0;
      block(buf_);
      fill_ = 0;
    }
    while (fill_ < 56) buf_[fill_++] = 0;
    for (int i = 7; i >= 0; --i) buf_[fill_++] = static_cast<unsigned char>(bits >> (8 * i));
    block(buf_);
    static const char* digits = "0123456789abcdef";
    std::string out;
    for (std::uint32_t w : h_)
      for (int i = 28; i >= 0; i -= 4) out.push_back(digits[(w >> i) & 0xfu]);
    return out;
  }

 private:
  static std::uint32_t rotr(std::uint32_t x, int r) { return (x >> r) | (x << (32 - r)); }
  void block(const unsigned char* p) {
    static const std::uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    std::uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = static_cast<std::uint32_t>(p[4 * i]) << 24 | static_cast<std::uint32_t>(p[4 * i + 1]) << 16 |
             static_cast<std::uint32_t>(p[4 * i + 2]) << 8 | static_cast<std::uint32_t>(p[4 * i + 3]);
    for (int i = 16; i < 64; ++i) {
      const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
      const std::uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
      h = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    h_[0] += a;
    h_[1] += b;
    h_[2] += c;
    h_[3] += d;
    h_[4] += e;
    h_[5] += f;
    h_[6] += g;
    h_[7] += h;
  }
  std::uint32_t h_[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  unsigned char buf_[64] = {};
  size_t fill_ = 0;
  std::uint64_t bits_ = 0;
};

// ------------------------------------------------------------------------------------------- library and instance
// create and destroy of every plug-in are called from one thread at a time (the header's promise), whichever solves
// run at once in the process
std::mutex& create_mutex() {
  static std::mutex m;
  return m;
}

// The bytes of a library, read once and kept where nobody can change them: a sealed anonymous file (memfd: the seals
// forbid every write, shrink and growth), or, where that is unavailable, a private copy in a directory that only this
// user can enter. The SHA-256 is of these bytes, and the dynamic loader maps exactly them (load_path).
struct Image {
  int fd = -1;              // the memfd, kept open while the library may be loaded (its /proc path names it)
  std::string load_path;    // /proc/self/fd/<fd>, or the private copy
  std::string dir;          // the private copy's directory ("" for a memfd)
  std::string sha256;
  void release() {
#if !defined(_WIN32)
    if (!dir.empty()) {
      ::unlink(load_path.c_str());
      ::rmdir(dir.c_str());
      dir.clear();
    }
    if (fd >= 0) ::close(fd);
    fd = -1;
#endif
  }
};

// One opened library, shared by every law made from the same bytes (closed when the last of them is released).
struct Library {
  void* handle = nullptr;
  Image image;
  // A law that does not declare thread safety is evaluated by one thread at a time, whoever calls it: the lock is the
  // library's, since the instances of one library may share its state (two materials of one library are never evaluated
  // at once either).
  mutable std::mutex eval_mutex;
  ~Library() {
#if !defined(_WIN32)
    if (handle) dlclose(handle);
    // a library the loader keeps mapped (for its own reasons) keeps its name too: the descriptor number stays taken, so
    // that no later load of other bytes is given this one under the same /proc name
    void* still = image.fd >= 0 ? dlopen(image.load_path.c_str(), RTLD_NOW | RTLD_NOLOAD) : nullptr;
    if (still) {
      dlclose(still);
      image.fd = -1;
    }
    image.release();
#endif
  }
};

// The loaded libraries, by the SHA-256 of their bytes: a second law of the same library shares the loaded copy.
std::mutex& library_mutex() {
  static std::mutex m;
  return m;
}
std::map<std::string, std::weak_ptr<Library>>& library_cache() {
  static std::map<std::string, std::weak_ptr<Library>> c;
  return c;
}

// One instance of the law (destroyed once, before its library is closed) with its copy of the descriptor. A law that
// does not declare thread safety is evaluated under its library's lock (Library::eval_mutex).
struct Instance {
  std::shared_ptr<const Library> lib;
  axmp_magnetic_law_v1 d{};
  void* inst = nullptr;
  ~Instance() {
    if (inst && d.destroy) {
      std::lock_guard<std::mutex> g(create_mutex());
      d.destroy(inst);
    }
  }
};

// ------------------------------------------------------------------------------------------------------ the laws
class IsoPluginLaw final : public BHLaw {
 public:
  IsoPluginLaw(std::shared_ptr<const Instance> in, double B_max, json details)
      : in_(std::move(in)), fn_(in_->d.evaluate_isotropic), B_max_(B_max),
        safe_((in_->d.flags & AXMP_LAW_THREAD_SAFE) != 0), details_(std::move(details)) {}
  // each asks for exactly its part: the evaluations of the engines are told apart from the load-time checks (all parts)
  double H(double B) const override { return part(B, AXMP_LAW_WANT_H, 0); }
  double dHdB(double B) const override { return part(B, AXMP_LAW_WANT_TANGENT, 1); }
  double energy(double B) const override { return part(B, AXMP_LAW_WANT_ENERGY, 2); }
  bool thread_safe() const noexcept override { return safe_; }
  LawRange range() const noexcept override {
    LawRange r;
    r.B_max_T = B_max_;
    return r;
  }
  LawReport report() const override {
    LawReport r;
    r.kind = "plugin";
    r.isotropic = true;
    r.symmetric_tangent = true;
    r.range = range();
    r.details = details_;
    return r;
  }

 private:
  double part(double B, unsigned want, int k) const {
    double out[3] = {kNaN, kNaN, kNaN};
    int status;
    if (safe_) {
      status = fn_(in_->inst, B, want, out);
    } else {  // one thread at a time, whoever calls (a scene or a sample after the solve, at any thread count), over
              // every instance of the library
      std::lock_guard<std::mutex> g(in_->lib->eval_mutex);
      status = fn_(in_->inst, B, want, out);
    }
    if (status != 0) return kNaN;
    return out[k];
  }
  std::shared_ptr<const Instance> in_;
  int (*fn_)(const void*, double, unsigned, double*);
  double B_max_;
  bool safe_;
  json details_;
};

class VecPluginLaw final : public MagneticLaw {
 public:
  VecPluginLaw(std::shared_ptr<const Instance> in, double B_max, json details)
      : in_(std::move(in)), fn_(in_->d.evaluate), B_max_(B_max),
        safe_((in_->d.flags & AXMP_LAW_THREAD_SAFE) != 0),
        sym_((in_->d.flags & AXMP_LAW_SYMMETRIC_TANGENT) != 0), details_(std::move(details)) {}
  bool symmetric_tangent() const noexcept override { return sym_; }
  bool thread_safe() const noexcept override { return safe_; }
  LawRange range() const noexcept override {
    LawRange r;
    r.B_max_T = B_max_;
    return r;
  }
  LawReport report() const override {
    LawReport r;
    r.kind = "plugin";
    r.isotropic = false;
    r.symmetric_tangent = sym_;
    r.range = range();
    r.details = details_;
    return r;
  }

 protected:
  void evaluate(const double B[3], double Bnorm, const LawContext& ctx, unsigned want,
                MagneticLawPoint& out) const noexcept override {
    axmp_law_context_v1 c;
    std::memset(&c, 0, sizeof c);
    c.size = sizeof c;
    c.T_K = ctx.T_K;
    c.frame = ctx.frame;
    c.strain = ctx.strain;
    c.state = nullptr;
    axmp_magnetic_law_point_v1 p;
    std::memset(&p, 0, sizeof p);
    p.size = sizeof p;
    p.extrapolated = 0;
    int status;
    if (safe_) {
      status = fn_(in_->inst, B, Bnorm, &c, want, &p);
    } else {  // one thread at a time, whoever calls, over every instance of the library
      std::lock_guard<std::mutex> g(in_->lib->eval_mutex);
      status = fn_(in_->inst, B, Bnorm, &c, want, &p);
    }
    if (status != 0) {
      if (want & LawWant::H)
        for (int i = 0; i < 3; ++i) out.H[i] = kNaN;
      if (want & LawWant::tangent)
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j) out.dHdB[i][j] = kNaN;
      if (want & LawWant::energy) out.w = kNaN;
      return;
    }
    if (want & LawWant::H)
      for (int i = 0; i < 3; ++i) out.H[i] = p.H[i];
    if (want & LawWant::tangent)
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) out.dHdB[i][j] = p.dHdB[3 * i + j];
    if (want & LawWant::energy) out.w = p.w;
    out.extrapolated = p.extrapolated != 0;
  }

 private:
  std::shared_ptr<const Instance> in_;
  int (*fn_)(const void*, const double*, double, const axmp_law_context_v1*, unsigned, axmp_magnetic_law_point_v1*);
  double B_max_;
  bool safe_, sym_;
  json details_;
};

// --------------------------------------------------------------------------------------------------- refusals
struct Refuser {
  std::string library;
  json law = nullptr;  // the descriptor's name, once read
  [[noreturn]] void operator()(const std::string& check, const std::string& what, const std::string& hint,
                               json details = json::object()) const {
    details["check"] = check;
    details["library"] = library;
    details["law"] = law;
    throw model::msg::law_plugin_refused(what, hint, details);
  }
  std::string name() const { return law.is_string() ? "'" + law.get<std::string>() + "'" : std::string("(unnamed)"); }
};

std::string num(double x) {
  char buf[40];
  std::snprintf(buf, sizeof buf, "%.6g", x);
  return buf;
}

double norm3(const double v[3]) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
double frob(const double K[3][3]) {
  double s = 0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) s += K[i][j] * K[i][j];
  return std::sqrt(s);
}
// a relative difference, 0 when both are 0
double rel(double diff, double ref) { return diff == 0.0 ? 0.0 : diff / std::fabs(ref); }

// The eigenvalues of a symmetric 3x3 matrix (cyclic Jacobi rotations), ascending.
std::vector<double> sym_eigenvalues(double A[3][3]) {
  for (int sweep = 0; sweep < 50; ++sweep) {
    double off = std::fabs(A[0][1]) + std::fabs(A[0][2]) + std::fabs(A[1][2]);
    if (off == 0.0) break;
    for (int p = 0; p < 2; ++p)
      for (int q = p + 1; q < 3; ++q) {
        if (A[p][q] == 0.0) continue;
        const double theta = (A[q][q] - A[p][p]) / (2.0 * A[p][q]);
        const double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
        for (int k = 0; k < 3; ++k) {  // A <- A J (columns p, q)
          const double akp = A[k][p], akq = A[k][q];
          A[k][p] = c * akp - s * akq;
          A[k][q] = s * akp + c * akq;
        }
        for (int k = 0; k < 3; ++k) {  // A <- J^T A (rows p, q)
          const double apk = A[p][k], aqk = A[q][k];
          A[p][k] = c * apk - s * aqk;
          A[q][k] = s * apk + c * aqk;
        }
        A[p][q] = A[q][p] = 0.0;
      }
  }
  std::vector<double> ev = {A[0][0], A[1][1], A[2][2]};
  std::sort(ev.begin(), ev.end());
  return ev;
}

// ------------------------------------------------------------------------------------------- the load-time checks
// The tolerances and their reasons are those of the documentation (docs/guides/plugin_laws.md).
constexpr double kTangentTol = 1e-6, kEnergyTol = 1e-6, kSymmetryTol = 1e-12, kConsistencyTol = 1e-12;
constexpr double kAdmissibleSlack = 1e-12;
constexpr int kPerDecade = 25;
const double kSteps[5] = {1e-3, 1e-4, 1e-5, 1e-6, 1e-7};
constexpr double kOneSidedMax = 1e-5;  // one-sided differences only at relative steps up to this

// One evaluation of all parts: the scalar entry (H, dH/dB, w at |B|) or the vector entry.
struct ScalarPoint {
  int status = 0;
  double H = kNaN, D = kNaN, w = kNaN;
  bool finite() const { return status == 0 && std::isfinite(H) && std::isfinite(D) && std::isfinite(w); }
  bool same(const ScalarPoint& o) const {
    return status == o.status && std::memcmp(&H, &o.H, sizeof H) == 0 && std::memcmp(&D, &o.D, sizeof D) == 0 &&
           std::memcmp(&w, &o.w, sizeof w) == 0;
  }
};
struct VectorPoint {
  int status = 0;
  double H[3] = {kNaN, kNaN, kNaN}, K[3][3] = {}, w = kNaN;
  bool finite() const {
    bool ok = status == 0 && std::isfinite(w);
    for (int i = 0; i < 3; ++i) {
      ok = ok && std::isfinite(H[i]);
      for (int j = 0; j < 3; ++j) ok = ok && std::isfinite(K[i][j]);
    }
    return ok;
  }
  bool same(const VectorPoint& o) const {
    return status == o.status && std::memcmp(H, o.H, sizeof H) == 0 && std::memcmp(K, o.K, sizeof K) == 0 &&
           std::memcmp(&w, &o.w, sizeof w) == 0;
  }
};

class Checker {
 public:
  Checker(const axmp_magnetic_law_v1& d, void* inst, double B_max, int threads, const Refuser& refuse)
      : d_(d), inst_(inst), refuse_(refuse), threads_(threads), iso_((d_.flags & AXMP_LAW_ISOTROPIC) != 0),
        sym_((d_.flags & AXMP_LAW_SYMMETRIC_TANGENT) != 0), safe_((d_.flags & AXMP_LAW_THREAD_SAFE) != 0) {
    // |B| = 0, then 1e-6 T x 10^(k/25), k = 0, 1, ..., up to the first value >= max(100 T, 4 B_max)
    const double end = std::isfinite(B_max) ? std::max(100.0, 4.0 * B_max) : 100.0;
    mags_.push_back(0.0);
    for (int k = 0;; ++k) {
      const double b = std::pow(10.0, -6.0 + static_cast<double>(k) / kPerDecade);
      mags_.push_back(b);
      if (b >= end) break;
    }
    const double r2 = 1.0 / std::sqrt(2.0), r3 = 1.0 / std::sqrt(3.0);
    dirs_ = {{1, 0, 0},       {0, 1, 0},        {0, 0, 1},       {r2, r2, 0},        {-r2, r2, 0},
             {r2, 0, r2},     {r2, 0, -r2},     {0, r2, r2},     {0, r2, -r2},       {r3, r3, r3},
             {r3, -r3, r3},   {0.36, -0.48, 0.8}, {-0.6, 0.64, 0.48}};
  }

  // The saturation polarization on the sample: the largest |J| = |B - mu0 H(B)| at its points (after run()).
  double J_saturation() const {
    double J = 0.0;
    if (iso_) {
      for (size_t r = 0; r < mags_.size(); ++r) J = std::max(J, mags_[r] - units::mu0 * base_s_[r].H);
      return J;
    }
    for (size_t r = 0; r < mags_.size(); ++r)
      for (size_t q = 0; q < dirs_.size(); ++q) {
        double B[3], Jv[3];
        base_point(r, q, B);
        for (int i = 0; i < 3; ++i) Jv[i] = B[i] - units::mu0 * base_v_[r][q].H[i];
        J = std::max(J, norm3(Jv));
      }
    return J;
  }

  json run() {
    json checks = json::object();
    checks["sample"] = {{"B_min_T", mags_[1]}, {"B_max_T", mags_.back()}, {"per_decade", kPerDecade},
                        {"points", static_cast<long>(mags_.size())}, {"directions", iso_ ? 1 : static_cast<int>(dirs_.size())}};
    if (iso_) run_isotropic(checks);
    else run_vector(checks);
    thread_safety(checks);
    return checks;
  }

 private:
  // ------------------------------------------------------------------ evaluations (every one asks for all parts)
  ScalarPoint scalar(double B) const {
    ScalarPoint p;
    double out[3] = {kNaN, kNaN, kNaN};
    p.status = d_.evaluate_isotropic(inst_, B, AXMP_LAW_WANT_ALL, out);
    p.H = out[0];
    p.D = out[1];
    p.w = out[2];
    return p;
  }
  VectorPoint vec(const double B[3]) const {
    VectorPoint v;
    axmp_law_context_v1 c;
    std::memset(&c, 0, sizeof c);
    c.size = sizeof c;
    c.T_K = kNaN;
    axmp_magnetic_law_point_v1 p;
    std::memset(&p, 0, sizeof p);
    p.size = sizeof p;
    for (int i = 0; i < 3; ++i) p.H[i] = kNaN;
    for (int i = 0; i < 9; ++i) p.dHdB[i] = kNaN;
    p.w = kNaN;
    v.status = d_.evaluate(inst_, B, norm3(B), &c, AXMP_LAW_WANT_ALL, &p);
    for (int i = 0; i < 3; ++i) {
      v.H[i] = p.H[i];
      for (int j = 0; j < 3; ++j) v.K[i][j] = p.dHdB[3 * i + j];
    }
    v.w = p.w;
    return v;
  }
  void base_point(size_t row, size_t dir, double B[3]) const {
    for (int i = 0; i < 3; ++i) B[i] = mags_[row] * dirs_[dir][i];
  }

  // ------------------------------------------------------------------ shared pieces
  [[noreturn]] void refuse_finite(size_t row, double Bn, int status, long dir) const {
    json det = {{"row", static_cast<long>(row)}, {"B_norm_T", Bn}, {"status", status}};
    if (dir >= 0) det["direction"] = {dirs_[dir][0], dirs_[dir][1], dirs_[dir][2]};
    refuse_("finite",
            "the plug-in law " + refuse_.name() + (status != 0 ? " failed (status " + std::to_string(status) + ")"
                                                                : std::string(" is not finite")) +
                " at |B| = " + num(Bn) + " T on the load-time sample",
            "Every evaluation must return 0 and finite H, dH/dB and w for every |B| from 0 to the end of the sample "
            "(details.row, details.B_norm_T); a law whose data end below it continues beyond them (B_max_T).",
            det);
  }
  [[noreturn]] void refuse_measured(const std::string& check, double measured, double tol, size_t row, const std::string& what,
                                    const std::string& hint, json extra = json::object()) const {
    extra["measured"] = measured;
    extra["tolerance"] = tol;
    extra["row"] = static_cast<long>(row);
    extra["B_norm_T"] = mags_[row];
    refuse_(check,
            "the plug-in law " + refuse_.name() + ": " + what + " (measured " + num(measured) + " at |B| = " + num(mags_[row]) +
                " T, tolerance " + num(tol) + ")",
            hint, extra);
  }
  // min over steps and forms of max(0, |difference - h_eff * slope| - R) / (h_eff * scale), R = 8 eps (|a| + |c|)
  struct Diff {
    double best = kInf;
    void add(double a, double c, double heff, double slope, double scale) {
      const double R = 8.0 * kEps * (std::fabs(a) + std::fabs(c));
      const double num = std::max(0.0, std::fabs((a - c) - heff * slope) - R);
      const double den = heff * std::fabs(scale);
      best = std::min(best, num == 0.0 ? 0.0 : (den > 0.0 ? num / den : kInf));
    }
  };

  // ------------------------------------------------------------------ isotropic laws
  void run_isotropic(json& checks) {
    const size_t n = mags_.size();
    // 1. finite: the sample, then the perturbed points
    base_s_.resize(n);
    for (size_t r = 0; r < n; ++r) {
      base_s_[r] = scalar(mags_[r]);
      if (!base_s_[r].finite()) refuse_finite(r, mags_[r], base_s_[r].status, -1);
    }
    plus_s_.assign(n, std::vector<ScalarPoint>(5));
    minus_s_.assign(n, std::vector<ScalarPoint>(5));
    for (size_t r = 1; r < n; ++r)
      for (int k = 0; k < 5; ++k) {
        const double h = kSteps[k] * mags_[r];
        plus_s_[r][k] = scalar(mags_[r] + h);
        if (!plus_s_[r][k].finite()) refuse_finite(r, mags_[r] + h, plus_s_[r][k].status, -1);
        minus_s_[r][k] = scalar(mags_[r] - h);
        if (!minus_s_[r][k].finite()) refuse_finite(r, mags_[r] - h, minus_s_[r][k].status, -1);
      }
    // the vector entry of an isotropic law, where it is given, at the sample in every direction
    std::vector<std::vector<VectorPoint>> vpts;
    if (d_.evaluate) {
      vpts.assign(n, std::vector<VectorPoint>(dirs_.size()));
      for (size_t r = 0; r < n; ++r)
        for (size_t q = 0; q < dirs_.size(); ++q) {
          double B[3];
          base_point(r, q, B);
          vpts[r][q] = vec(B);
          if (!vpts[r][q].finite()) refuse_finite(r, norm3(B), vpts[r][q].status, static_cast<long>(q));
        }
    }
    // 2. zero: H(0) = 0 and w(0) = 0
    const double nu_vac = 1.0 / units::mu0;
    const double tolH = 1e-12 * nu_vac * 1.0, tolW = 1e-12 * nu_vac * 0.5;
    if (std::fabs(base_s_[0].H) > tolH || std::fabs(base_s_[0].w) > tolW)
      refuse_("zero",
              "the plug-in law " + refuse_.name() + " gives H(0) = " + num(base_s_[0].H) + " A/m and w(0) = " +
                  num(base_s_[0].w) + " J/m^3; an isotropic law has H(0) = 0 and w(0) = 0",
              "H and w vanish at B = 0 (to 1e-12 of the vacuum values at 1 T): a law with a remanent or offset field is not "
              "an isotropic B-H law.",
              {{"H_A_m", base_s_[0].H}, {"w_J_m3", base_s_[0].w}, {"tolerance_H_A_m", tolH}, {"tolerance_w_J_m3", tolW}});
    checks["zero"] = {{"H_A_m", base_s_[0].H}, {"w_J_m3", base_s_[0].w}};
    // 3. the vector entry against the composition of the scalar one (H = nu B, K = nu I + 2 dnu B B^T, w)
    if (d_.evaluate) {
      const double D0 = base_s_[0].D;
      double worst = 0.0;
      size_t wrow = 0;
      for (size_t r = 0; r < n; ++r)
        for (size_t q = 0; q < dirs_.size(); ++q) {
          double B[3];
          base_point(r, q, B);
          const double Bn = norm3(B);
          const ScalarPoint s = Bn == mags_[r] ? base_s_[r] : scalar(Bn);
          if (!s.finite()) refuse_finite(r, Bn, s.status, static_cast<long>(q));
          const double nu = Bn < 1e-12 ? D0 : s.H / Bn;
          const double dnu = Bn < 1e-9 ? 0.0 : (s.D - s.H / Bn) / (2.0 * Bn * Bn);
          double Hc[3], Kc[3][3], dH[3], dK[3][3];
          for (int i = 0; i < 3; ++i) {
            Hc[i] = B[i] * nu;
            dH[i] = vpts[r][q].H[i] - Hc[i];
            for (int j = 0; j < 3; ++j) {
              Kc[i][j] = (i == j ? nu : 0.0) + 2.0 * dnu * B[i] * B[j];
              dK[i][j] = vpts[r][q].K[i][j] - Kc[i][j];
            }
          }
          const double m = std::max({rel(norm3(dH), norm3(Hc)), rel(frob(dK), frob(Kc)), rel(std::fabs(vpts[r][q].w - s.w), s.w)});
          if (!(m <= worst)) {
            worst = m;
            wrow = r;
          }
        }
      if (!(worst <= kConsistencyTol))
        refuse_measured("isotropic_consistency", worst, kConsistencyTol, wrow,
                        "its vector entry (evaluate) disagrees with the vector law of its scalar entry (H = (H(|B|)/|B|) B)",
                        "An isotropic law's vector form is defined by evaluate_isotropic; evaluate, where given, must give the "
                        "same values (or leave it NULL).");
      checks["isotropic_consistency"] = {{"max", worst}, {"tolerance", kConsistencyTol}};
    } else {
      checks["isotropic_consistency"] = {{"skipped", "no vector entry: the scalar entry defines the vector law"}};
    }
    // 4. the tangent against differences of H
    {
      double worst = 0.0;
      size_t wrow = 1;
      for (size_t r = 1; r < n; ++r) {
        const double m = scalar_difference(r, true);
        if (!(m <= worst)) {
          worst = m;
          wrow = r;
        }
      }
      if (!(worst <= kTangentTol))
        refuse_measured("tangent", worst, kTangentTol, wrow, "its tangent dH/dB disagrees with differences of its H",
                        "dH/dB must be the derivative of H (relative error at most 1e-6, measured with central and one-sided "
                        "differences at steps of 1e-3 to 1e-7 of |B|).");
      checks["tangent"] = {{"max", worst}, {"tolerance", kTangentTol}};
    }
    // 5. symmetry: an isotropic tangent is symmetric by construction
    checks["symmetry"] = {{"skipped", "isotropic: nu I + 2 dnu/d(B^2) B B^T is symmetric"}};
    // 6. the energy against differences of w
    {
      double worst = 0.0;
      size_t wrow = 1;
      for (size_t r = 1; r < n; ++r) {
        const double m = scalar_difference(r, false);
        if (!(m <= worst)) {
          worst = m;
          wrow = r;
        }
      }
      if (!(worst <= kEnergyTol))
        refuse_measured("energy", worst, kEnergyTol, wrow, "its energy density w is not the integral of its H",
                        "w(B) must be int_0^B H dB (relative error of dw/dB against H at most 1e-6).");
      checks["energy"] = {{"max", worst}, {"tolerance", kEnergyTol}};
    }
    // 7. admissibility: 0 < dH/dB <= 1/mu0 and H increasing
    {
      long count = 0;
      long first = -1;
      std::string reason;
      double Dmin = kInf, Dmax = 0.0;
      for (size_t r = 0; r < n; ++r) {
        const double D = base_s_[r].D;
        Dmin = std::min(Dmin, D);
        Dmax = std::max(Dmax, D);
        std::string why;
        if (!(D > 0.0)) why = "dH/dB is not positive";
        else if (!(D <= nu_vac * (1.0 + kAdmissibleSlack))) why = "dH/dB exceeds 1/mu0";
        else if (r > 0 && !(base_s_[r].H > base_s_[r - 1].H)) why = "H does not increase";
        if (!why.empty()) {
          ++count;
          if (first < 0) {
            first = static_cast<long>(r);
            reason = why;
          }
        }
      }
      if (first >= 0) {
        const size_t r = static_cast<size_t>(first);
        refuse_("admissibility",
                "the plug-in law " + refuse_.name() + " is not admissible: " + reason + " at |B| = " + num(mags_[r]) +
                    " T (dH/dB = " + num(base_s_[r].D) + " A/(m T); the limit 1/mu0 is " + num(nu_vac) + "), at " +
                    std::to_string(count) + " of the " + std::to_string(n) + " sample points",
                "A B-H law has 0 < dH/dB <= 1/mu0 (it is never less permeable than vacuum, and H increases with B).",
                {{"row", first}, {"B_norm_T", mags_[r]}, {"dHdB", base_s_[r].D}, {"limit", nu_vac}, {"count", count},
                 {"reason", reason}});
      }
      checks["admissibility"] = {{"dHdB_min", Dmin}, {"dHdB_max", Dmax}, {"limit", nu_vac}};
    }
  }

  // the measured defect of the tangent (tangent = true: dH against D) or of the energy (dw against H) at row r
  double scalar_difference(size_t r, bool tangent) const {
    const ScalarPoint& c = base_s_[r];
    const double slope = tangent ? c.D : c.H;
    auto val = [tangent](const ScalarPoint& p) { return tangent ? p.H : p.w; };
    Diff m;
    for (int k = 0; k < 5; ++k) {
      const double h = kSteps[k] * mags_[r];
      const ScalarPoint &p = plus_s_[r][k], &q = minus_s_[r][k];
      m.add(val(p), val(q), (mags_[r] + h) - (mags_[r] - h), slope, slope);
      if (kSteps[k] <= kOneSidedMax) {
        m.add(val(p), val(c), (mags_[r] + h) - mags_[r], slope, slope);
        m.add(val(c), val(q), mags_[r] - (mags_[r] - h), slope, slope);
      }
    }
    return m.best;
  }

  // ------------------------------------------------------------------ other laws
  void run_vector(json& checks) {
    const size_t n = mags_.size(), nd = dirs_.size();
    // 1. finite: the sample in every direction, then the perturbed points along the three axes
    base_v_.assign(n, std::vector<VectorPoint>(nd));
    for (size_t r = 0; r < n; ++r)
      for (size_t q = 0; q < nd; ++q) {
        double B[3];
        base_point(r, q, B);
        base_v_[r][q] = vec(B);
        if (!base_v_[r][q].finite()) refuse_finite(r, norm3(B), base_v_[r][q].status, static_cast<long>(q));
      }
    pert_v_.assign(n, std::vector<std::vector<VectorPoint>>(nd, std::vector<VectorPoint>(30)));
    for (size_t r = 1; r < n; ++r)
      for (size_t q = 0; q < nd; ++q)
        for (int ax = 0; ax < 3; ++ax)
          for (int k = 0; k < 5; ++k)
            for (int sgn = 0; sgn < 2; ++sgn) {
              double B[3];
              base_point(r, q, B);
              const double h = kSteps[k] * mags_[r];
              B[ax] = sgn == 0 ? B[ax] + h : B[ax] - h;
              VectorPoint& v = pert_v_[r][q][(ax * 5 + k) * 2 + sgn];
              v = vec(B);
              if (!v.finite()) refuse_finite(r, norm3(B), v.status, static_cast<long>(q));
            }
    // 2. zero: w(0) = 0 (a law with H(0) != 0 is an offset law; its energy still starts at 0)
    const double nu_vac = 1.0 / units::mu0;
    const double tolW = 1e-12 * nu_vac * 0.5;
    if (std::fabs(base_v_[0][0].w) > tolW)
      refuse_("zero", "the plug-in law " + refuse_.name() + " gives w(0) = " + num(base_v_[0][0].w) + " J/m^3, not 0",
              "The energy density is int_0^B H . dB: it vanishes at B = 0.",
              {{"w_J_m3", base_v_[0][0].w}, {"tolerance_w_J_m3", tolW}});
    checks["zero"] = {{"w_J_m3", base_v_[0][0].w}};
    checks["isotropic_consistency"] = {{"skipped", "not declared isotropic"}};
    // 4. the tangent, per axis: |dH - h K e_k| / (h ||K||_F)
    {
      double worst = 0.0;
      size_t wrow = 1;
      for (size_t r = 1; r < n; ++r)
        for (size_t q = 0; q < nd; ++q) {
          const double m = vector_difference(r, q, true);
          if (!(m <= worst)) {
            worst = m;
            wrow = r;
          }
        }
      if (!(worst <= kTangentTol))
        refuse_measured("tangent", worst, kTangentTol, wrow, "its tangent dH/dB disagrees with differences of its H",
                        "dHdB[3 i + j] must be dH_i/dB_j (row-major; relative error at most 1e-6 of ||dH/dB||).");
      checks["tangent"] = {{"max", worst}, {"tolerance", kTangentTol}};
    }
    // 5. symmetry where declared
    if (sym_) {
      double worst = 0.0;
      size_t wrow = 0;
      for (size_t r = 0; r < n; ++r)
        for (size_t q = 0; q < nd; ++q) {
          const VectorPoint& v = base_v_[r][q];
          double A[3][3];
          for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) A[i][j] = v.K[i][j] - v.K[j][i];
          const double m = rel(frob(A), frob(v.K));
          if (!(m <= worst)) {
            worst = m;
            wrow = r;
          }
        }
      if (!(worst <= kSymmetryTol))
        refuse_measured("symmetry", worst, kSymmetryTol, wrow, "its tangent is declared symmetric and is not",
                        "Declare AXMP_LAW_SYMMETRIC_TANGENT only for a law with an energy potential (dH/dB symmetric).");
      checks["symmetry"] = {{"max", worst}, {"tolerance", kSymmetryTol}};
    } else {
      checks["symmetry"] = {{"skipped", "declared not symmetric"}};
    }
    // 6. the energy where the tangent is declared symmetric
    if (sym_) {
      double worst = 0.0;
      size_t wrow = 1;
      for (size_t r = 1; r < n; ++r)
        for (size_t q = 0; q < nd; ++q) {
          const double m = vector_difference(r, q, false);
          if (!(m <= worst)) {
            worst = m;
            wrow = r;
          }
        }
      if (!(worst <= kEnergyTol))
        refuse_measured("energy", worst, kEnergyTol, wrow, "its energy density w is not a potential of its H",
                        "w(B) must be int_0^B H . dB, with grad w = H (relative error at most 1e-6 of |H|).");
      checks["energy"] = {{"max", worst}, {"tolerance", kEnergyTol}};
    } else {
      checks["energy"] = {{"skipped", "the tangent is declared not symmetric: w is not a potential of H"}};
    }
    // 7. admissibility: the eigenvalues of the symmetric part of the tangent in (0, 1/mu0]
    {
      long count = 0;
      long first = -1;
      std::vector<double> first_ev;
      double lo = kInf, hi = 0.0;
      for (size_t r = 0; r < n; ++r)
        for (size_t q = 0; q < (r == 0 ? 1 : nd); ++q) {
          const VectorPoint& v = base_v_[r][q];
          double S[3][3];
          for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) S[i][j] = 0.5 * (v.K[i][j] + v.K[j][i]);
          const std::vector<double> ev = sym_eigenvalues(S);
          lo = std::min(lo, ev.front());
          hi = std::max(hi, ev.back());
          if (!(ev.front() > 0.0) || !(ev.back() <= nu_vac * (1.0 + kAdmissibleSlack))) {
            ++count;
            if (first < 0) {
              first = static_cast<long>(r);
              first_ev = ev;
            }
          }
        }
      if (first >= 0) {
        const std::string reason = !(first_ev.front() > 0.0) ? "the tangent is not positive definite"
                                                              : "an eigenvalue of the tangent exceeds 1/mu0";
        refuse_("admissibility",
                "the plug-in law " + refuse_.name() + " is not admissible: " + reason + " at |B| = " +
                    num(mags_[static_cast<size_t>(first)]) + " T (eigenvalues of the symmetric part " + num(first_ev[0]) + ", " +
                    num(first_ev[1]) + ", " + num(first_ev[2]) + " A/(m T); the limit 1/mu0 is " + num(nu_vac) + ")",
                "A magnetic law has the eigenvalues of (dH/dB + dH/dB^T)/2 in (0, 1/mu0].",
                {{"row", first}, {"B_norm_T", mags_[static_cast<size_t>(first)]}, {"eigenvalues", first_ev}, {"limit", nu_vac},
                 {"count", count}, {"reason", reason}});
      }
      checks["admissibility"] = {{"eigenvalue_min", lo}, {"eigenvalue_max", hi}, {"limit", nu_vac}};
    }
  }

  double vector_difference(size_t r, size_t q, bool tangent) const {
    const VectorPoint& c = base_v_[r][q];
    const double scale = tangent ? frob(c.K) : norm3(c.H);
    double worst = 0.0;
    for (int ax = 0; ax < 3; ++ax) {
      double B0[3];
      base_point(r, q, B0);
      double best = kInf;
      for (int k = 0; k < 5; ++k) {
        const double h = kSteps[k] * mags_[r];
        const VectorPoint &p = pert_v_[r][q][(ax * 5 + k) * 2], &m = pert_v_[r][q][(ax * 5 + k) * 2 + 1];
        const double hp = (B0[ax] + h) - B0[ax], hm = B0[ax] - (B0[ax] - h);
        auto form = [&](const VectorPoint& a, const VectorPoint& b, double heff) {
          double num = 0.0, R = 0.0;
          if (tangent) {
            double e[3];
            for (int i = 0; i < 3; ++i) e[i] = (a.H[i] - b.H[i]) - heff * c.K[i][ax];
            R = 8.0 * kEps * (norm3(a.H) + norm3(b.H));
            num = std::max(0.0, norm3(e) - R);
          } else {
            R = 8.0 * kEps * (std::fabs(a.w) + std::fabs(b.w));
            num = std::max(0.0, std::fabs((a.w - b.w) - heff * c.H[ax]) - R);
          }
          const double den = heff * scale;
          best = std::min(best, num == 0.0 ? 0.0 : (den > 0.0 ? num / den : kInf));
        };
        form(p, m, hp + hm);
        if (kSteps[k] <= kOneSidedMax) {
          form(p, c, hp);
          form(c, m, hm);
        }
      }
      worst = std::max(worst, best);
    }
    return worst;
  }

  // ------------------------------------------------------------------ 8. thread safety
  void thread_safety(json& checks) {
    if (!safe_ && threads_ > 1)
      refuse_("thread_safety",
              "the plug-in law " + refuse_.name() + " does not declare AXMP_LAW_THREAD_SAFE, and this solve may run " +
                  std::to_string(threads_) + " OpenMP threads, which evaluate laws concurrently",
              "Run the solve on one thread (set OMP_NUM_THREADS=1), or make the law's evaluation functions safe to call "
              "concurrently on one instance and declare AXMP_LAW_THREAD_SAFE.",
              {{"declared", false}, {"threads", threads_}});
    std::string concurrent = "not run";
    int used = 1;
    if (safe_ && threads_ > 1) {
      used = std::min(threads_, 4);
      std::vector<long> bad_row(used, -1);
      std::vector<std::thread> pool;
      for (int t = 0; t < used; ++t)
        pool.emplace_back([this, t, &bad_row]() { bad_row[t] = concurrent_pass(); });
      for (auto& th : pool) th.join();
      long row = -1;
      for (long b : bad_row)
        if (b >= 0 && (row < 0 || b < row)) row = b;
      if (row >= 0)
        refuse_("thread_safety",
                "the plug-in law " + refuse_.name() + " declares AXMP_LAW_THREAD_SAFE, and evaluated from " +
                    std::to_string(used) + " threads at once it gave other values than on one thread (first at |B| = " +
                    num(mags_[static_cast<size_t>(row)]) + " T)",
                "A thread-safe law is a pure function of its arguments: no shared mutable state in the instance or the "
                "library. Remove the declaration (the solve then needs OMP_NUM_THREADS=1) or fix the law.",
                {{"declared", true}, {"threads", used}, {"row", row}, {"B_norm_T", mags_[static_cast<size_t>(row)]}});
      concurrent = "passed";
    }
    checks["thread_safety"] = {{"declared", safe_}, {"threads", threads_}, {"concurrent", concurrent}};
    if (concurrent == "passed") checks["thread_safety"]["concurrent_threads"] = used;
  }
  // the whole sample again, compared bit for bit with the serial pass; returns the first row that differs, or -1
  long concurrent_pass() const {
    const size_t n = mags_.size();
    if (iso_) {
      for (size_t r = 0; r < n; ++r) {
        if (!scalar(mags_[r]).same(base_s_[r])) return static_cast<long>(r);
        if (r == 0) continue;
        for (int k = 0; k < 5; ++k) {
          const double h = kSteps[k] * mags_[r];
          if (!scalar(mags_[r] + h).same(plus_s_[r][k]) || !scalar(mags_[r] - h).same(minus_s_[r][k]))
            return static_cast<long>(r);
        }
      }
      return -1;
    }
    for (size_t r = 0; r < n; ++r)
      for (size_t q = 0; q < dirs_.size(); ++q) {
        double B[3];
        base_point(r, q, B);
        if (!vec(B).same(base_v_[r][q])) return static_cast<long>(r);
      }
    return -1;
  }

  const axmp_magnetic_law_v1& d_;
  void* inst_;
  const Refuser& refuse_;
  int threads_;
  bool iso_, sym_, safe_;
  std::vector<double> mags_;
  std::vector<std::vector<double>> dirs_;
  std::vector<ScalarPoint> base_s_;
  std::vector<std::vector<ScalarPoint>> plus_s_, minus_s_;
  std::vector<std::vector<VectorPoint>> base_v_;
  std::vector<std::vector<std::vector<VectorPoint>>> pert_v_;
};

// Reads the library file once, hashing it, into an Image (see Image). Returns "" or why it could not.
std::string read_image(const std::string& path, Image& im) {
#if defined(_WIN32)
  (void)path;
  (void)im;
  return "magnetic-law plug-ins are not supported on this platform";
#else
  const int in = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (in < 0) return std::strerror(errno);
  struct stat st;
  if (::fstat(in, &st) != 0 || !S_ISREG(st.st_mode)) {
    ::close(in);
    return "not a regular file";
  }
  const std::string base = std::filesystem::path(path).filename().string();
  int out = -1;
#if defined(MFD_ALLOW_SEALING) && defined(F_ADD_SEALS)
  out = ::memfd_create(("axmp-plugin:" + base).c_str(), MFD_CLOEXEC | MFD_ALLOW_SEALING);
#endif
  std::string copy;
  if (out < 0) {  // no sealed memory file: a private copy in a new directory of mode 0700
    const char* t = std::getenv("TMPDIR");
    std::string tmpl = std::string(t && *t ? t : "/tmp") + "/axmp-plugin-XXXXXX";
    std::vector<char> name(tmpl.begin(), tmpl.end());
    name.push_back('\0');
    if (!::mkdtemp(name.data())) {
      const std::string why = std::string("cannot make a private directory for the library's copy: ") + std::strerror(errno);
      ::close(in);
      return why;
    }
    im.dir = name.data();
    copy = im.dir + "/" + base;
    out = ::open(copy.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0700);
    if (out < 0) {
      const std::string why = std::string("cannot write the library's private copy: ") + std::strerror(errno);
      ::close(in);
      ::rmdir(im.dir.c_str());
      im.dir.clear();
      return why;
    }
  }
  Sha256 h;
  std::vector<unsigned char> buf(1 << 16);
  std::string why;
  for (;;) {
    const ssize_t n = ::read(in, buf.data(), buf.size());
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) {
      why = std::string("cannot read it: ") + std::strerror(errno);
      break;
    }
    if (n == 0) break;
    h.update(buf.data(), static_cast<size_t>(n));
    for (ssize_t done = 0; done < n;) {
      const ssize_t w = ::write(out, buf.data() + done, static_cast<size_t>(n - done));
      if (w < 0 && errno == EINTR) continue;
      if (w <= 0) {
        why = std::string("cannot copy it: ") + std::strerror(errno);
        break;
      }
      done += w;
    }
    if (!why.empty()) break;
  }
  ::close(in);
  if (im.dir.empty()) {
    im.fd = out;
    im.load_path = "/proc/self/fd/" + std::to_string(out);
#if defined(F_ADD_SEALS)
    // from now on nobody can write, shrink or grow it, or remove the seals
    if (why.empty() && ::fcntl(out, F_ADD_SEALS, F_SEAL_WRITE | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL) != 0)
      why = std::string("cannot seal the library's bytes: ") + std::strerror(errno);
#endif
  } else {
    ::fchmod(out, 0500);
    ::close(out);
    im.load_path = copy;
  }
  if (!why.empty()) {
    im.release();
    return why;
  }
  im.sha256 = h.hex();
  return "";
#endif
}

// The test hook of the window between reading a library and loading it: with AXMP_TEST_PLUGIN_LOAD_PAUSE=<stem> the
// loader writes <stem>.read (the digest of the bytes it read) and waits (up to 60 s) for <stem>.go before it loads them,
// so that a test can replace the file in between.
void test_load_pause(const std::string& sha) {
  const char* stem = std::getenv("AXMP_TEST_PLUGIN_LOAD_PAUSE");
  if (!stem || !*stem) return;
  std::ofstream(std::string(stem) + ".read") << sha << "\n";
  const std::string go = std::string(stem) + ".go";
  const auto t0 = std::chrono::steady_clock::now();
  while (!std::filesystem::exists(go) && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(60))
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
}

std::string absolute_path(const std::string& p) {
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::path a = fs::weakly_canonical(fs::absolute(fs::path(p), ec), ec);
  if (ec || a.empty()) {
    ec.clear();
    a = fs::absolute(fs::path(p), ec);
    if (ec) return p;
  }
  return a.string();
}

}  // namespace

std::string file_sha256(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw Error("cannot read '" + path + "': " + std::strerror(errno));
  Sha256 h;
  std::vector<char> buf(1 << 16);
  while (f) {
    f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    const std::streamsize got = f.gcount();
    if (got > 0) h.update(reinterpret_cast<const unsigned char*>(buf.data()), static_cast<size_t>(got));
  }
  if (f.bad()) throw Error("cannot read '" + path + "'");
  return h.hex();
}

std::shared_ptr<const MagneticLaw> load_magnetic_law_plugin(const std::string& library, const json& parameters,
                                                            const PluginLoadOptions& options) {
  Refuser refuse;
  refuse.library = absolute_path(library);
  const std::string& path = refuse.library;
  const int threads = options.threads > 0 ? options.threads : omp_get_max_threads();
  if (!parameters.is_object())
    refuse("create", "the parameters of the plug-in law are not a JSON object", "Give \"parameters\" as an object.");

  // 1. the library's bytes, read once into a sealed memory file (or a private copy) and hashed, before anything opens
  // them (opening a library runs its code): the pin is checked on these bytes, and they are the bytes the loader maps
  auto lib = std::make_shared<Library>();
  const std::string unread = read_image(path, lib->image);
  if (!unread.empty())
    refuse("open", "the magnetic-law plug-in '" + path + "' cannot be read: " + unread,
           "Give the path of a shared library built against axionmultiphysics/magnetic_law_plugin.h (a relative path is "
           "resolved against the solve's working directory).",
           {{"message", unread}});
  const std::string sha = lib->image.sha256;
  if (!options.sha256.empty() && options.sha256 != sha)
    refuse("sha256",
           "the SHA-256 of '" + path + "' is " + sha + ", not the pinned " + options.sha256 + ": the library was not opened",
           "The file is not the one the design pinned: check where it came from, then update bh.sha256 (or remove the pin).",
           {{"expected", options.sha256}, {"found", sha}});
  test_load_pause(sha);

#if defined(_WIN32)
  refuse("open", "magnetic-law plug-ins are not supported on Windows in this version", "Use a Linux or macOS build.",
         {{"message", "not supported on this platform"}});
#else
  // 2. open those bytes (or share the copy already loaded from the same bytes)
  {
    std::lock_guard<std::mutex> g(library_mutex());
    std::weak_ptr<Library>& slot = library_cache()[sha];
    if (auto loaded = slot.lock()) {
      lib = loaded;
    } else {
      lib->handle = dlopen(lib->image.load_path.c_str(), RTLD_NOW | RTLD_LOCAL);
      if (!lib->handle) {
        const char* m = dlerror();
        const std::string message = m ? m : "dlopen failed";
        refuse("open", "the magnetic-law plug-in '" + path + "' cannot be opened: " + message,
               "Give the path of a shared library built against axionmultiphysics/magnetic_law_plugin.h, with every library "
               "it needs on the loader's search path (it is loaded from a sealed copy of its bytes, so $ORIGIN in its "
               "run path does not name its directory).",
               {{"message", message}});
      }
      slot = lib;
    }
  }
  // 3. the entry and the descriptor
  dlerror();
  void* sym = dlsym(lib->handle, AXMP_MAGNETIC_LAW_V1_ENTRY);
  if (!sym)
    refuse("entry", "'" + path + "' does not export " AXMP_MAGNETIC_LAW_V1_ENTRY,
           "Export `const axmp_magnetic_law_v1* " AXMP_MAGNETIC_LAW_V1_ENTRY "(void)` with AXMP_PLUGIN_EXPORT and C linkage.",
           {{"symbol", AXMP_MAGNETIC_LAW_V1_ENTRY}});
  axmp_magnetic_law_v1_entry_fn entry = nullptr;
  static_assert(sizeof entry == sizeof sym, "a function pointer is a data pointer here");
  std::memcpy(&entry, &sym, sizeof entry);
  const axmp_magnetic_law_v1* src = entry();
  if (!src)
    refuse("descriptor", AXMP_MAGNETIC_LAW_V1_ENTRY " of '" + path + "' returned no descriptor",
           "Return the address of a descriptor of static storage duration.");
  // 4. the descriptor: its size first, then never past it
  const size_t size = src->size;
  if (size < AXMP_MAGNETIC_LAW_V1_CORE_SIZE)
    refuse("descriptor_size",
           "the descriptor of '" + path + "' states " + std::to_string(size) + " bytes, fewer than the " +
               std::to_string(AXMP_MAGNETIC_LAW_V1_CORE_SIZE) + " of the core of version 1",
           "Set size = sizeof(axmp_magnetic_law_v1) as the plug-in is compiled.",
           {{"size", size}, {"minimum", AXMP_MAGNETIC_LAW_V1_CORE_SIZE}});
  axmp_magnetic_law_v1 d;
  std::memset(&d, 0, sizeof d);
  std::memcpy(&d, src, std::min(size, sizeof d));
  if (d.name) refuse.law = std::string(d.name);
  if (d.abi_version != AXMP_MAGNETIC_LAW_ABI_VERSION)
    refuse("abi_version",
           "'" + path + "' implements version " + std::to_string(d.abi_version) +
               " of the magnetic-law plug-in interface; this version of axionMultiPhysics reads version 1",
           "Build the plug-in against the header of this version (axionmultiphysics.plugin_include_dir()).",
           {{"found", d.abi_version}, {"supported", json::array({1})}});
  const bool iso = (d.flags & AXMP_LAW_ISOTROPIC) != 0, sym_tangent = (d.flags & AXMP_LAW_SYMMETRIC_TANGENT) != 0;
  std::string reason;
  if (!d.name) reason = "the descriptor has no name";
  else if (!d.create || !d.destroy) reason = "create and destroy are required";
  else if (d.flags & ~(AXMP_LAW_THREAD_SAFE | AXMP_LAW_SYMMETRIC_TANGENT | AXMP_LAW_ISOTROPIC))
    reason = "flags has bits that version 1 does not define (" + std::to_string(d.flags) + ")";
  else if (iso && !d.evaluate_isotropic) reason = "AXMP_LAW_ISOTROPIC is declared without evaluate_isotropic";
  else if (!iso && d.evaluate_isotropic) reason = "evaluate_isotropic is given without AXMP_LAW_ISOTROPIC";
  else if (!iso && !d.evaluate) reason = "a law that is not isotropic needs evaluate";
  else if (iso && !sym_tangent) reason = "an isotropic law has a symmetric tangent: declare AXMP_LAW_SYMMETRIC_TANGENT";
  else if (d.coenergy && (!sym_tangent || d.state_size > 0))
    reason = "a co-energy needs a symmetric tangent and no law state";
  if (!reason.empty())
    refuse("declarations", "the descriptor of '" + path + "' is inconsistent: " + reason,
           "See the rules of the descriptor in axionmultiphysics/magnetic_law_plugin.h.", {{"reason", reason}});
  for (int i = 0; i < 4; ++i)
    if (d.reserved[i])
      refuse("reserved", "the descriptor of '" + path + "' sets reserved[" + std::to_string(i) + "], which version 1 keeps NULL",
             "Leave the reserved entries NULL.", {{"index", i}});

  // 5. create
  const std::string text = parameters.dump();
  std::vector<std::string> names;
  std::vector<double> values;
  for (auto it = parameters.begin(); it != parameters.end(); ++it)
    if (it.value().is_number()) {
      names.push_back(it.key());
      values.push_back(it.value().get<double>());
    }
  std::vector<const char*> name_ptrs;
  for (const auto& s : names) name_ptrs.push_back(s.c_str());
  axmp_law_parameters_v1 p;
  std::memset(&p, 0, sizeof p);
  p.size = sizeof p;
  p.json = text.c_str();
  p.count = names.size();
  p.names = name_ptrs.empty() ? nullptr : name_ptrs.data();
  p.values = values.empty() ? nullptr : values.data();
  void* inst = nullptr;
  double B_max = kInf;
  char message[1024] = {0};
  int status;
  {
    std::lock_guard<std::mutex> g(create_mutex());
    status = d.create(&p, &inst, &B_max, message, sizeof message);
  }
  message[sizeof message - 1] = 0;
  if (status != 0)
    refuse("create",
           "the plug-in law " + refuse.name() + " of '" + path + "' could not be created (status " + std::to_string(status) +
               ")" + (message[0] ? std::string(": ") + message : std::string()),
           "Check the law's parameters (\"parameters\" in the design's bh) against the plug-in's documentation.",
           {{"message", std::string(message)}, {"status", status}});
  if (!inst)
    refuse("create", "create of the plug-in law " + refuse.name() + " returned success and no instance",
           "create must set *instance on success.", {{"message", std::string(message)}, {"status", status}});
  auto instance = std::make_shared<Instance>();
  instance->lib = lib;
  instance->d = d;
  instance->inst = inst;
  if (!(B_max > 0.0))
    refuse("range", "create of the plug-in law " + refuse.name() + " set B_max_T = " + num(B_max) + ", which is not > 0",
           "Leave B_max_T infinite (no data end) or set it to the end of the law's data, > 0 T.", {{"B_max_T", B_max}});

  // 6. the checks on the sample (a law without thread safety: under its library's lock, as every evaluation of it, so
  // that they never overlap an evaluation of another law of the library made meanwhile by another thread)
  Checker checker(d, inst, B_max, threads, refuse);
  json checks;
  {
    std::unique_lock<std::mutex> serial;
    if (!(d.flags & AXMP_LAW_THREAD_SAFE)) serial = std::unique_lock<std::mutex>(lib->eval_mutex);
    checks = checker.run();
  }

  // 7. the law and its report
  json details = {{"form", "plugin"},
                  {"library", path},
                  {"sha256", sha},
                  {"name", std::string(d.name)},
                  {"version", d.version ? json(std::string(d.version)) : json(nullptr)},
                  {"abi_version", d.abi_version},
                  {"descriptor_size", size},
                  {"flags", {{"thread_safe", (d.flags & AXMP_LAW_THREAD_SAFE) != 0}, {"symmetric_tangent", sym_tangent},
                             {"isotropic", iso}}},
                  {"coenergy", d.coenergy != 0},
                  {"state_size", d.state_size},
                  {"evaluate_H", d.evaluate_H != nullptr},
                  {"parameters", parameters},
                  {"B_max_T", std::isfinite(B_max) ? json(B_max) : json(nullptr)},
                  {"J_saturation_T", checker.J_saturation()},
                  {"J_saturation_source", "sample"},
                  {"checks", checks}};
  if (iso) return std::make_shared<IsoPluginLaw>(instance, B_max, std::move(details));
  return std::make_shared<VecPluginLaw>(instance, B_max, std::move(details));
#endif
}

}  // namespace axmp
