// Magnetic constitutive laws.
#pragma once

#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "axionmultiphysics/spec.hpp"

namespace axmp {

class BHLaw;

// The per-quadrature-point history of a law with state (hysteresis). Declared only: its layout and meaning are
// defined with the first law that has state. Until then every law is stateless and callers pass no state.
struct LawState;

// What a call of MagneticLaw::eval computes (a bit mask).
struct LawWant {
  static constexpr unsigned H = 1u;        // MagneticLawPoint::H
  static constexpr unsigned tangent = 2u;  // MagneticLawPoint::dHdB
  static constexpr unsigned energy = 4u;   // MagneticLawPoint::w
  static constexpr unsigned all = 7u;
};

// A tally of evaluations, owned by the caller (one per thread; merge them afterwards). A law never writes elsewhere.
struct LawUsage {
  long long evaluations = 0;        // calls of eval that recorded here
  long long extrapolated = 0;       // of which the point was beyond the law's data (MagneticLawPoint::extrapolated)
  double max_B_extrapolated = 0.0;  // the largest |B| passed among those, T; 0 when there was none
  void merge(const LawUsage& other);  // adds the counts, keeps the larger maximum
};

// Where and in what condition a law is evaluated. Every member has a default meaning "none".
struct LawContext {
  double T_K = std::numeric_limits<double>::quiet_NaN();  // temperature at the point, K; NaN: the law's own
  const double* frame = nullptr;    // 9 numbers, row-major R: material components = R * (caller's components);
                                    // nullptr: the material axes are the caller's axes
  const double* strain = nullptr;   // 6 numbers (convention fixed by the first law that reads it); nullptr: none
  const LawState* state = nullptr;  // the committed state at the point (read only); nullptr: none
  LawUsage* usage = nullptr;        // the tally this evaluation is recorded in; nullptr: not recorded
};

// One point of a law. Plain data.
struct MagneticLawPoint {
  double H[3];         // A/m
  double dHdB[3][3];   // A/(m T): dHdB[i][j] = dH_i / dB_j
  double w;            // J/m^3: the energy density, int_0^B H . dB
  bool extrapolated;   // the point is beyond the law's data (its continuation was used)
};

// The extent of a law's data.
struct LawRange {
  double B_max_T = std::numeric_limits<double>::infinity();  // |B| up to which the law is its data or its closed
                                                             // form; beyond it, its continuation
};

// What a law says about itself.
struct LawReport {
  std::string kind;                                    // "knee", "table", ...; details["form"] is "legacy" for
                                                       // the original string-named B-H laws
  bool isotropic = false;
  bool symmetric_tangent = true;
  LawRange range;
  nlohmann::json details = nlohmann::json::object();  // the law's own parameters and checks (a JSON object)
};

// A magnetic constitutive law H(B) (B-driven), its tangent and its energy density. A law is immutable after
// construction: evaluation is a pure function of its arguments, safe from several threads at once unless
// thread_safe() is false, and records only into the caller's memory (the point and the context's tally).
class MagneticLaw {
 public:
  virtual ~MagneticLaw() = default;
  // The scalar view of an isotropic law (H = nu(|B|) B), or nullptr.
  virtual const BHLaw* isotropic() const noexcept { return nullptr; }
  // False only for a law whose tangent is not symmetric (no energy merit; solved by the path without one).
  virtual bool symmetric_tangent() const noexcept { return true; }
  // False for a law that must not be evaluated from several threads at once.
  virtual bool thread_safe() const noexcept { return true; }
  // The extent of the law's data (cheap: no allocation).
  virtual LawRange range() const noexcept = 0;
  virtual LawReport report() const = 0;
  // One point, always with the law's continuation beyond its data. B: the field in the caller's orthonormal basis
  // (T). Bnorm: |B| as the caller computes it; an isotropic law uses it as given (callers compute |B| in more than
  // one way, and the result must be the one of the caller's |B|). want: a mask of LawWant; the parts not asked for
  // are unspecified, out.extrapolated is always written (false unless the law sets it). out must not alias B. Never throws (values for non-finite
  // input are unspecified). With ctx.usage, the call is recorded there.
  void eval(const double B[3], double Bnorm, const LawContext& ctx, unsigned want, MagneticLawPoint& out) const noexcept;

 protected:
  // The law's evaluation, called once by eval with its arguments unchanged.
  virtual void evaluate(const double B[3], double Bnorm, const LawContext& ctx, unsigned want,
                        MagneticLawPoint& out) const noexcept = 0;
};

// Anhysteretic, monotone B-H law H(B) for soft iron. The isotropic MagneticLaw: its vector form is H = nu(|B|) B,
// dH/dB = nu I + 2 dnu/d(B^2) B B^T and w = energy(|B|) at the |B| the caller passes.
class BHLaw : public MagneticLaw {
 public:
  virtual ~BHLaw() = default;
  // H, dHdB, energy (and range()) must not throw: the vector evaluation is noexcept and would terminate.
  virtual double H(double B) const = 0;      // A/m, B >= 0
  virtual double dHdB(double B) const = 0;   // A/(m T)
  virtual double energy(double B) const = 0; // J/m^3: int_0^B H db
  // Reluctivity nu = H/B (m/H) and d nu / d(B^2).
  double nu(double B) const;
  double dnu_dB2(double B) const;
  // Initial (B -> 0) reluctivity.
  double nu0() const { return dHdB(0.0); }
  // Inverse law B(H) for H >= 0 (safeguarded Newton on the monotone H(B)).
  double B_of_H(double H) const;
  // The flux densities (T, any order, appended) where dH/dB or d2H/dB2 may jump: the joints of the law's closed form, a
  // cut, the data end and the end of a continuation, and the nodes of a stored cubic. The quadratures of an effective
  // curve split their integrals there.
  virtual void joints(std::vector<double>& B_T) const { (void)B_T; }
  const BHLaw* isotropic() const noexcept final { return this; }

 protected:
  // The scalar law at the caller's |B|; the context is not used (an isotropic B-H law has no frame, temperature,
  // strain or state). Beyond range().B_max_T the point is flagged extrapolated.
  void evaluate(const double B[3], double Bnorm, const LawContext& ctx, unsigned want,
                MagneticLawPoint& out) const noexcept final;
};

// H = B/(mu0 mu_r) below B_sat, then slope 1/mu0 (a simple saturation model).
class KneeBH : public BHLaw {
 public:
  KneeBH(double mu_r, double B_sat) : mur_(mu_r), Bs_(B_sat) {}
  double H(double B) const override;
  double dHdB(double B) const override;
  double energy(double B) const override;
  LawRange range() const noexcept override;  // a closed form for every B: no data end
  LawReport report() const override;

 private:
  double mur_, Bs_;
};

// Monotone piecewise-cubic Hermite interpolation (Fritsch-Carlson) of a
// tabulated curve through (0, 0); linear continuation with slope 1/mu0 above
// the last point.
class TableBH : public BHLaw {
 public:
  TableBH(std::vector<double> B, std::vector<double> H);
  double H(double B) const override;
  double dHdB(double B) const override;
  double energy(double B) const override;
  LawRange range() const noexcept override;  // the last given B; beyond it, the linear continuation
  LawReport report() const override;

 private:
  std::vector<double> B_, H_, m_, E_;  // nodes, values, slopes, cumulative energy
  int seg(double B) const;
};

// The law of a material's object-form bh (a tabulated magnetization, "bh": {"law": "table", ...}): the monotone cubic
// of M against asinh(H/H*) through the processed rows, resampled once into one C1 piecewise cubic of H against B, which
// is what the solver evaluates (value, exact derivative, exact integral), and continued beyond the data by the declared
// rule (the continuation never throws; whether its use at the converged state is an error is the caller's).
class MagnetizationTableBH : public BHLaw {
 public:
  explicit MagnetizationTableBH(const spec::BHCurve& c);  // c.object; rows from the parser
  double H(double B) const override;
  double dHdB(double B) const override;
  double energy(double B) const override;
  LawRange range() const noexcept override;  // B at the last row
  LawReport report() const override;
  // The construction's verdicts, for the parser.
  bool resampled() const { return resample_ok_; }       // false: the cubic could not be made to follow the interpolant
  bool tail_admissible() const { return tail_ok_; }     // false: the approach-to-saturation tail is not monotone
  double tail_Ms() const { return Ms_; }
  double tail_a() const { return a_; }
  double tail_b() const { return b_; }
  double last_magnetization() const { return MN_; }
  double J_continued_T() const;                         // mu0 M of the "saturation" continuation
  // The joints of the interpolant: the flux density of every data row (the last is the data end) and the end of the blend.
  // The resampling nodes between them are not joints: the cubic follows the interpolant to 1e-8 there.
  void joints(std::vector<double>& B_T) const override;
  // B at the field h inside the stored cubic or on the line beyond it (a direct solve on the segment that holds h, much
  // cheaper than the generic inversion). False, with B untouched, where the law is the approach-to-saturation tail.
  bool B_of_H_inside(double h, double& B) const;

 private:
  double P(double s) const;                              // the interpolant of M against s = asinh(H/H*)
  double dP(double s) const;
  double tail_H(double B) const;                         // H of the approach-to-saturation tail at B > B_N
  double Mt(double h) const { return Ms_ * (1.0 - a_ / h - b_ / (h * h)); }
  double dMt(double h) const { return Ms_ * (a_ / (h * h) + 2.0 * b_ / (h * h * h)); }
  int seg(double B) const;
  std::vector<double> s_, M_, m_;       // nodes s, values M and slopes dP/ds of the interpolant
  std::vector<double> rowB_;            // B of each data row
  std::vector<double> B_, H_, g_, E_;   // the stored cubic: nodes, H, dH/dB and the integral of H dB at each node
  double Hs_ = 1, BN_ = 0, HN_ = 0, MN_ = 0, gN_ = 0, qN_ = 0, LB_ = 0, Be_ = 0, He_ = 0, wN_ = 0, wE_ = 0;
  bool tail_ = false, tail_ok_ = true, resample_ok_ = true;
  double Ms_ = 0, a_ = 0, b_ = 0;
  double maxdev_ = 0, spread_ = 0;  // resampling deviation (largest of the check points); spread of the differential permeability
  int nodes_ = 0;
  nlohmann::json details_;
};

// The registered kinds of magnetic law of the object form of bh, each with the smallest document that builds one (the
// table that the law-consistency tests enumerate); the kinds are the single list used by the parser, the schema and
// the unknown-kind error.
const std::vector<std::pair<std::string, nlohmann::json>>& magnetic_law_documents();
std::vector<std::string> magnetic_law_kinds();

std::unique_ptr<BHLaw> make_bh(const spec::BHCurve& c);

// The law of a soft-magnetic material as the engines hold it: one shared object per material, which the engines evaluate
// through its MagneticLaw interface (each element or role keeps the pointer and, for an isotropic law, its scalar view
// isotropic()). The legacy and object forms are make_bh's laws.
std::shared_ptr<const MagneticLaw> make_law(const spec::BHCurve& c);

// The law report of a material of kind soft_magnetic of a parsed design (`axmp material`, Design.material_report): the
// law's kind, form and details, its initial permeability and saturation polarization, a fixed log-spaced sample of the
// law with the extremes of its permeabilities, its checks, the design's findings at the material, the stated
// assumptions, and, for each |B| of at_B_T (T, finite, >= 0), the law evaluated there (key "evaluated"; omitted when
// at_B_T is empty). Deterministic. Throws Error for a name that is not a material of the design (built-ins included)
// and for a bad value of at_B_T, and Error law.not_applicable for a material that is not of kind soft_magnetic.
nlohmann::json material_report(const spec::Design& d, const std::string& material, const std::vector<double>& at_B_T);

}  // namespace axmp
