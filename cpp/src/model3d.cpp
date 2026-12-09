#include "shell_map.hpp"
#include "axionmultiphysics/model3d.hpp"
#include "axionmultiphysics/mesher_input_3d.hpp"
#include "axionmultiphysics/fw2d.hpp"

#include "model3d_impl.hpp"
#include "body_constraints.hpp"
#include "body_layer.hpp"
#include "magnetic_kernels.hpp"
#include "model_errors.hpp"
#include "law_statistics.hpp"
#include "law_scalars.hpp"
#include "newton_continuation.hpp"
#include "newton_fault.hpp"
#include "newton_inexact.hpp"
#include "law_findings.hpp"
#include "plugin_laws.hpp"
#include "newton_marks.hpp"
#include "newton_line_search.hpp"
#include "small_signal.hpp"
#include "surface_losses3d.hpp"
#include "model3d_psi_exterior.hpp"
#include "background_terms.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <fstream>
#include <map>
#include <limits>
#include <numeric>
#include <set>

#include "axionmultiphysics/adapt.hpp"
#include "axionmultiphysics/axi.hpp"
#include "axionmultiphysics/core.hpp"
#include "axionmultiphysics/cost.hpp"
#include "axionmultiphysics/device.hpp"
#include "axionmultiphysics/scan.hpp"
#include "axionmultiphysics/sym_solver.hpp"
#include "axionmultiphysics/topology.hpp"
#include "axionmultiphysics/units.hpp"

namespace axmp {

using units::mu0;
using units::pi;

namespace {

// Where hypre runs, for the results ("cpu", or "cuda:0 (NVIDIA A40)"); set by configure_hypre_gpu.
std::string& hypre_device_label() {
  static std::string label = "cpu";
  return label;
}

// hypre on the GPU that $AXMP_DEVICE asks for (device.hpp): device memory and execution for every hypre object created
// from here on. MFEM stays on the host and copies vectors and matrices into hypre's memory at each hypre call, so the
// host code below never reads a stale copy (docs/validation/gpu.md). Once per process.
void configure_hypre_gpu(const DeviceRequest& dev) {
  static bool done = false;
  if (done) return;
#if defined(HYPRE_USING_CUDA) || defined(HYPRE_USING_HIP)
  int count = 0;
#if defined(HYPRE_USING_CUDA)
  if (cudaGetDeviceCount(&count) != cudaSuccess) count = 0;
  (void)cudaGetLastError();  // a failed query leaves a sticky error that hypre would report later as its own
#else
  if (hipGetDeviceCount(&count) != hipSuccess) count = 0;
  (void)hipGetLastError();
#endif
  AXMP_REQUIRE(count > 0, "AXMP_DEVICE='" + configure_device() + "' but no GPU is visible to this process", "",
              "Run where a GPU is visible (on a cluster: in a job that requests one; docs/install.md, \"GPU builds\"), "
              "check CUDA_VISIBLE_DEVICES, or unset AXMP_DEVICE to run on the CPU.");
  int nranks = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &nranks);
  AXMP_REQUIRE(nranks == 1, strcat("AXMP_DEVICE='", configure_device(), "' with ", nranks,
                                  " MPI ranks: hypre on a GPU is validated on one rank only"), "",
              "Two and 14 ranks sharing one GPU crashed or hung in the first 3D solve (a cudaFree error in MFEM's "
              "memory manager, an invalid rank in a halo exchange; docs/validation/gpu.md); one GPU per rank was not "
              "tried. Run one rank with the GPU, or unset AXMP_DEVICE to run the ranks on the CPU.");
  const int id = dev.id < 0 ? 0 : dev.id;  // "cuda": the first visible GPU (one rank, above)
  AXMP_REQUIRE(id < count, strcat("AXMP_DEVICE='", configure_device(), "' asks for GPU ", id, " but ", count,
                                 " are visible to this process"), "",
              "Use a smaller index, or the backend alone for the first visible GPU.");
  std::string name;
#if defined(HYPRE_USING_CUDA)
  MFEM_GPU_CHECK(cudaSetDevice(id));
  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, id) == cudaSuccess) name = prop.name;
#else
  MFEM_GPU_CHECK(hipSetDevice(id));
  hipDeviceProp_t prop;
  if (hipGetDeviceProperties(&prop, id) == hipSuccess) name = prop.name;
#endif
  HYPRE_SetMemoryLocation(HYPRE_MEMORY_DEVICE);
  HYPRE_SetExecutionPolicy(HYPRE_EXEC_DEVICE);
  // PMIS coarsening (BoomerAMG on a GPU) draws random numbers. From cuRAND, whose state carries over from one AMG setup
  // to the next, two identical solves in one process differ at the solver tolerance; the host generator is reseeded
  // for every setup, so repeated solves are bit-identical (docs/validation/gpu.md).
  HYPRE_SetUseGpuRand(0);
  HYPRE_DeviceInitialize();
  hypre_device_label() = strcat(dev.gpu, ":", id, " (", name, ")");
  log(1, "  hypre on " + hypre_device_label());
#else
  throw Error("AXMP_DEVICE='" + configure_device() + "' but the hypre of this build has no GPU support", "",
              "Build the GPU stack with scripts/build_deps_gpu.sh (hypre with CUDA) and configure against it; see "
              "docs/install.md, \"GPU builds\".");
#endif
  done = true;
}

void ensure_mpi() {
  int inited = 0;
  MPI_Initialized(&inited);
  if (!inited) mfem::Mpi::Init();
  const DeviceRequest& dev = device_request();
  // A GPU request: hypre's own default policy (device), not MFEM's (the host, where MFEM always runs).
  if (!dev.gpu.empty()) mfem::Hypre::configure_runtime_policy_from_mfem = false;
  mfem::Hypre::Init();
  if (!dev.gpu.empty()) configure_hypre_gpu(dev);
}

int run_mesher(const std::string& mesher, const std::string& input, const std::string& log);

// ---------------------------------------------------------------- vector sources
// Piecewise source current density: per element attribute, a callable J(x).
class SourceJ : public mfem::VectorCoefficient {
 public:
  explicit SourceJ() : mfem::VectorCoefficient(3) {}
  std::map<int, std::function<void(const mfem::Vector&, mfem::ElementTransformation&, mfem::Vector&)>> by_attr;
  void Eval(mfem::Vector& V, mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip) override {
    V.SetSize(3);
    V = 0.0;
    auto it = by_attr.find(T.Attribute);
    if (it == by_attr.end()) return;
    mfem::Vector x(3);
    T.Transform(ip, x);
    it->second(x, T, V);
  }
};

// A field of the serial mesh evaluated in the matching local element of the partitioned mesh (same vertex
// order, so the same reference point): projection of serial ND fields onto the parallel spaces is exact.
class SerialFieldCoefficient : public mfem::VectorCoefficient {
 public:
  SerialFieldCoefficient(mfem::Mesh& serial, const mfem::GridFunction& g, const std::vector<int>& loc2ser)
      : mfem::VectorCoefficient(3), m_(serial), g_(g), l2s_(loc2ser) {}
  void Eval(mfem::Vector& V, mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip) override {
    mfem::ElementTransformation* Ts = m_.GetElementTransformation(l2s_[T.ElementNo]);
    Ts->SetIntPoint(&ip);
    g_.GetVectorValue(*Ts, ip, V);
  }

 private:
  mfem::Mesh& m_;
  const mfem::GridFunction& g_;
  const std::vector<int>& l2s_;
};

// The reverse: a field of the partitioned mesh evaluated in a serial element owned by this rank.
class LocalFieldCoefficient : public mfem::VectorCoefficient {
 public:
  LocalFieldCoefficient(mfem::ParMesh& pm, const mfem::ParGridFunction& g, const std::vector<int>& ser2loc)
      : mfem::VectorCoefficient(3), pm_(pm), g_(g), s2l_(ser2loc) {}
  void Eval(mfem::Vector& V, mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip) override {
    mfem::ElementTransformation* Tl = pm_.GetElementTransformation(s2l_[T.ElementNo]);
    Tl->SetIntPoint(&ip);
    g_.GetVectorValue(*Tl, ip, V);
  }

 private:
  mfem::ParMesh& pm_;
  const mfem::ParGridFunction& g_;
  const std::vector<int>& s2l_;
};

double allsum(double v) {
  MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return v;
}
double allmax(double v) {
  MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return v;
}
double allmin(double v) {
  MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  return v;
}
void allsum(double* v, int n) { MPI_Allreduce(MPI_IN_PLACE, v, n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD); }
double gdot(const mfem::Vector& a, const mfem::Vector& b) { return mfem::InnerProduct(MPI_COMM_WORLD, a, b); }
// a NaN entry makes the norm NaN (std::max(0.0, NaN) would make it 0: a residual that is not finite read as zero)
double gnorm(const mfem::Vector& a) {
  const double s = gdot(a, a);
  return std::isnan(s) ? s : std::sqrt(std::max(0.0, s));
}

// unit azimuthal direction about an axis (origin o, unit direction a) and distance rho
void azimuthal(const mfem::Vector& x, const spec::Vec3& o, const spec::Vec3& a, double phi[3], double& rho) {
  double d[3] = {x(0) - o.x, x(1) - o.y, x(2) - o.z};
  double an = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
  double u[3] = {a.x / an, a.y / an, a.z / an};
  double along = d[0] * u[0] + d[1] * u[1] + d[2] * u[2];
  double rv[3] = {d[0] - along * u[0], d[1] - along * u[1], d[2] - along * u[2]};
  rho = std::sqrt(rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]);
  // phi = u x r_hat
  phi[0] = (u[1] * rv[2] - u[2] * rv[1]) / std::max(rho, 1e-300);
  phi[1] = (u[2] * rv[0] - u[0] * rv[2]) / std::max(rho, 1e-300);
  phi[2] = (u[0] * rv[1] - u[1] * rv[0]) / std::max(rho, 1e-300);
}

}  // namespace

// ================================================================== implementation (model3d_impl.hpp)

Model3D::Model3D(spec::Design d) : d_(std::move(d)), p_(std::make_unique<Impl>()) {}

// gathered copy of a field on the serial mesh, identical on every rank (face-based and point post-processing):
// element-wise projection of the local field, shared DOFs averaged over their contributions
std::unique_ptr<mfem::ParGridFunction> Model3D::Impl::gather(const mfem::ParGridFunction& u) {
  if (!view_mesh) {
    view_mesh = std::make_unique<mfem::ParMesh>(MPI_COMM_SELF, *serial);
    view_fes = std::make_unique<mfem::ParFiniteElementSpace>(view_mesh.get(), fec.get());
  }
  std::vector<int> ser2loc(serial->GetNE(), -1);
  for (size_t e = 0; e < loc2ser.size(); ++e) ser2loc[loc2ser[e]] = static_cast<int>(e);
  auto g = std::make_unique<mfem::ParGridFunction>(view_fes.get());
  mfem::Vector cnt(g->Size());
  *g = 0.0;
  cnt = 0.0;
  LocalFieldCoefficient uc(*pmesh, u, ser2loc);
  mfem::Array<int> vd;
  mfem::Vector vals;
  mfem::DofTransformation dt;
  for (size_t e = 0; e < loc2ser.size(); ++e) {
    const int s2 = loc2ser[e];
    view_fes->GetElementVDofs(s2, vd, dt);
    vals.SetSize(vd.Size());
    view_fes->GetFE(s2)->Project(uc, *view_mesh->GetElementTransformation(s2), vals);
    if (!dt.IsIdentity()) dt.TransformPrimal(vals);  // face DOFs of order >= 2 Nedelec tetrahedra
    g->AddElementVector(vd, vals);
    for (int k : vd) cnt(k >= 0 ? k : -1 - k) += 1.0;
  }
  MPI_Allreduce(MPI_IN_PLACE, g->GetData(), g->Size(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, cnt.GetData(), cnt.Size(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  for (int i = 0; i < g->Size(); ++i)
    if (cnt(i) > 0) (*g)(i) /= cnt(i);
  return g;
}
Model3D::~Model3D() = default;

std::string worst_elements_note(Model3D::Impl& P, const std::string& listed_in) {
  namespace mq = mesh_quality;
  mfem::ParMesh& pm = *P.pmesh;
  const long seq = pm.GetSequence();
  const long nodes_seq = pm.GetNodesSequence();
  auto region = [&P](int attr) {
    auto it = P.region_of_attr.find(attr);
    return it != P.region_of_attr.end() ? it->second : strcat("attribute ", attr);
  };
  mq::DescribeOptions opt;
  opt.three_d = true;
  opt.imported_file = P.mesh_info.value("imported_mesh_file", std::string());
  opt.listed_in = listed_in;
  int stale = (P.wq_mesh != &pm || P.wq_seq != seq || P.wq_nodes_seq != nodes_seq) ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &stale, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);  // every rank or none recomputes
  if (!stale) return mq::describe(P.wq_summary, region, opt);
  constexpr int keep = 5;
  constexpr int head = 5;  // number of records, elements, inverted, distorted, flat
  const int ne = pm.GetNE();
  // global element numbers: the serial ones (the partition keeps them in loc2ser), else, if any rank lacks that map,
  // a running offset over the ranks (decided collectively)
  int unmapped = P.loc2ser.size() == static_cast<size_t>(ne) ? 0 : 1;
  MPI_Allreduce(MPI_IN_PLACE, &unmapped, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  std::vector<int> global(ne);
  if (!unmapped) {
    global = P.loc2ser;
  } else {
    int offset = 0;
    MPI_Exscan(&ne, &offset, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (P.rank == 0) offset = 0;
    for (int e = 0; e < ne; ++e) global[e] = offset + e;
  }
  const mq::Summary local = mq::scan(pm, keep, &global);
  const int width = head + keep * mq::kRecordDoubles;
  std::vector<double> mine(width, 0.0);
  mine[0] = static_cast<double>(local.worst.size());
  mine[1] = static_cast<double>(local.elements);
  mine[2] = static_cast<double>(local.inverted);
  mine[3] = static_cast<double>(local.distorted);
  mine[4] = static_cast<double>(local.flat);
  for (size_t k = 0; k < local.worst.size(); ++k) mq::pack(local.worst[k], &mine[head + k * mq::kRecordDoubles]);
  std::vector<double> all(static_cast<size_t>(width) * P.nranks);
  MPI_Allgather(mine.data(), width, MPI_DOUBLE, all.data(), width, MPI_DOUBLE, MPI_COMM_WORLD);
  mq::Summary total;
  total.dim = pm.Dimension();
  for (int r = 0; r < P.nranks; ++r) {
    const double* rec = &all[static_cast<size_t>(r) * width];
    mq::Summary part;
    part.elements = static_cast<long long>(rec[1]);
    part.inverted = static_cast<long long>(rec[2]);
    part.distorted = static_cast<long long>(rec[3]);
    part.flat = static_cast<long long>(rec[4]);
    for (int k = 0; k < static_cast<int>(rec[0]); ++k)
      part.worst.push_back(mq::unpack(rec + head + k * mq::kRecordDoubles));
    mq::merge(total, part, keep);
  }
  P.wq_summary = total;
  P.mesh_info["worst_elements"] = mq::to_json(total, region);
  P.wq_mesh = &pm;
  P.wq_seq = seq;
  P.wq_nodes_seq = nodes_seq;
  const std::string text = mq::describe(total, region, opt);
  log(1, "solver failure:" + text);
  return text;
}

namespace {

int run_mesher(const std::string& mesher, const std::string& input, const std::string& logf) {
  return axi::run_process({mesher, input}, logf);
}

// axmp-mesher's warnings in its log ("axmp-mesher: WARNING: ..." or "axmp-mesher: warning: ..."), for the results: a
// curved mesh that is not reproducible, for one, is said only there.
std::vector<std::string> mesher_warnings(const std::string& logf) {
  std::vector<std::string> out;
  std::ifstream f(logf);
  std::string line;
  while (std::getline(f, line))
    if (line.rfind("axmp-mesher: WARNING", 0) == 0 || line.rfind("axmp-mesher: warning", 0) == 0)
      if (std::find(out.begin(), out.end(), line) == out.end()) out.push_back(line);
  return out;
}

// Conductor bodies: connected components (through faces) of the elements satisfying `in`.
std::vector<int> bodies_of(const mfem::Mesh& m, const std::function<bool(int)>& in, int& nb) {
  const int ne = m.GetNE();
  std::vector<int> b(ne, -1);
  const mfem::Table& el2el = const_cast<mfem::Mesh&>(m).ElementToElementTable();
  nb = 0;
  std::vector<int> st;
  for (int s = 0; s < ne; ++s) {
    if (b[s] >= 0 || !in(s)) continue;
    b[s] = nb;
    st.push_back(s);
    while (!st.empty()) {
      int e = st.back();
      st.pop_back();
      const int* row = el2el.GetRow(e);
      for (int k = 0; k < el2el.RowSize(e); ++k) {
        int n = row[k];
        if (b[n] < 0 && in(n)) {
          b[n] = nb;
          st.push_back(n);
        }
      }
    }
    ++nb;
  }
  return b;
}

// Reluctivity of a field state. Elements with a B-H law use nu(|B|) of the field `A`;
// others use the constant per-attribute value.
// "Infinity shell" [R1, R2) mapped onto [R1, infinity) by rho' = R1 (R2 - R1)/(R2 - rho) (radial stretch about
// the centre c). In the computational coordinates the vacuum reluctivity becomes the tensor
//   nu_eff = nu0 [ (1/f') (I - r r^T) + (f' rho^2 / f^2) r r^T ],  f = rho', f' = d rho'/d rho,
// and A . B integrands (Psi) are invariant. attr < 0: no shell.
struct ShellMap {
  int attr = -1;
  double R1 = 0, R2 = 0, c[3] = {0, 0, 0};
  bool in(const mfem::ElementTransformation& T) const { return attr > 0 && T.Attribute == attr; }
  void tensor(mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip, double nu0, mfem::DenseMatrix& K) const {
    mfem::Vector x(3);
    T.Transform(ip, x);
    double d[3] = {x(0) - c[0], x(1) - c[1], x(2) - c[2]};
    const double rho = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    const double f = R1 * (R2 - R1) / std::max(R2 - rho, 1e-12 * R2), fp = f / std::max(R2 - rho, 1e-12 * R2);
    const double at = 1.0 / fp, ar = fp * rho * rho / (f * f);
    K.SetSize(3);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        const double rr = d[i] * d[j] / (rho * rho);
        K(i, j) = nu0 * (at * ((i == j ? 1.0 : 0.0) - rr) + ar * rr);
      }
  }
};

// The background component tangential to the nearest cut side of a grid at the point (r, z), taken on the edge itself
// (the r side carries B_z, the z sides B_r; the axis side is not a cut).
double tangential_at_edge(const BackgroundField& bg, double r_lo, double r_hi, double z_lo, double z_hi, double r,
                          double z) {
  r = std::clamp(r, r_lo, r_hi);
  z = std::clamp(z, z_lo, z_hi);
  double best = r_hi - r;
  int side = 0;  // 0: r = r_hi, 1: z = z_hi, 2: z = z_lo, 3: r = r_lo
  if (z_hi - z < best) best = z_hi - z, side = 1;
  if (z - z_lo < best) best = z - z_lo, side = 2;
  if (r_lo > 0 && r - r_lo < best) side = 3;
  double br = 0, bz = 0;
  if (side == 0 || side == 3) {
    bg.B(side == 0 ? r_hi : r_lo, z, br, bz);
    return std::fabs(bz);
  }
  bg.B(r, side == 1 ? z_hi : z_lo, br, bz);
  return std::fabs(br);
}

// "'a'", "'a' and 'b'", "'a', 'b' and 'c'"
std::string quoted_list(const std::vector<std::string>& names) {
  std::string s;
  for (size_t i = 0; i < names.size(); ++i) s += (i == 0 ? "" : (i + 1 == names.size() ? " and " : ", ")) + ("'" + names[i] + "'");
  return s;
}

// A magnetic element of the reduced-field formulation with a background: outside the mapped shell (the caller checks),
// with a B-H law or a linear reluctivity other than the vacuum's (nu_attr holds exactly 1/mu0 for every other material).
inline bool magnetic_element(const BHLaw* law, double nu_e) { return law || nu_e != 1.0 / mu0; }

// The background flux density at the transformation's current integration point (physical elements).
inline void background_at(const Model3D::Impl& P, mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip,
                          double bb[3]) {
  mfem::Vector x(3);
  T.Transform(ip, x);
  P.bg_at(x, bb);
}

class NuBCoefficient : public mfem::VectorCoefficient {  // nu(|B|) B (tensor in the shell), for residuals
 public:
  // bg: the model, when the reduced field of a design with a background and nonlinear iron is solved; then a magnetic
  // element evaluates the law at B_tot = B_bg + curl A and gives F = H(B_tot) - nu_vac B_bg
  NuBCoefficient(const mfem::ParGridFunction& A, const std::vector<const BHLaw*>& bh, const mfem::Vector& nu_attr,
                 const ShellMap& sh, const Model3D::Impl* bg = nullptr)
      : mfem::VectorCoefficient(3), A_(A), bh_(bh), nu_(nu_attr), sh_(sh), bg_(bg) {}
  void Eval(mfem::Vector& V, mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip) override {
    T.SetIntPoint(&ip);
    V.SetSize(3);
    A_.GetCurl(T, V);
    if (sh_.in(T)) {
      mfem::DenseMatrix K;
      sh_.tensor(T, ip, nu_(T.Attribute - 1), K);
      mfem::Vector B(V);
      K.Mult(B, V);
      return;
    }
    const BHLaw* law = bh_[T.ElementNo];
    double* v = V.GetData();  // scaled in place, F = nu(|B|) B
    if (bg_ && magnetic_element(law, nu_(T.Attribute - 1))) {
      double bb[3];
      background_at(*bg_, T, ip, bb);
      magnetic::flux_3d(law, nu_(T.Attribute - 1), v, 0.0, bb, v);
      return;
    }
    magnetic::flux_3d(law, nu_(T.Attribute - 1), v, law ? V.Norml2() : 0.0, nullptr, v);
  }

 private:
  const mfem::ParGridFunction& A_;
  const std::vector<const BHLaw*>& bh_;
  const mfem::Vector& nu_;
  const ShellMap& sh_;
  const Model3D::Impl* bg_;
};
// Differential (tangent) reluctivity nu I + 2 dnu/dB^2 B B^T, or the secant nu(|B|) I.
class NuTensorCoefficient : public mfem::MatrixCoefficient {
 public:
  // A == nullptr: linear values (iron at its initial permeability); shell elements get the mapped tensor.
  // bg: the model, for the reduced field of a design with a background and nonlinear iron: the law of an iron element
  // is evaluated at B_tot = B_bg + curl A
  NuTensorCoefficient(const mfem::ParGridFunction* A, const std::vector<const BHLaw*>& bh, const mfem::Vector& nu_attr,
                      bool secant, const ShellMap& sh, const Model3D::Impl* bg = nullptr)
      : mfem::MatrixCoefficient(3), A_(A), bh_(bh), nu_(nu_attr), secant_(secant), sh_(sh), bg_(bg) {}
  void Eval(mfem::DenseMatrix& K, mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip) override {
    T.SetIntPoint(&ip);
    if (sh_.in(T)) {
      sh_.tensor(T, ip, nu_(T.Attribute - 1), K);
      return;
    }
    K.SetSize(3);
    const BHLaw* law = A_ ? bh_[T.ElementNo] : nullptr;  // without A_: the linear values
    double c[3] = {0.0, 0.0, 0.0}, b = 0.0, bb[3];
    const double* Bbg = nullptr;
    if (law) {
      mfem::Vector B(3);
      A_->GetCurl(T, B);
      b = B.Norml2();
      for (int i = 0; i < 3; ++i) c[i] = B(i);
      if (bg_) {
        background_at(*bg_, T, ip, bb);
        Bbg = bb;
      }
    }
    double Kc[3][3];
    magnetic::tangent_3d(law, nu_(T.Attribute - 1), c, b, Bbg, secant_, Kc);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) K(i, j) = Kc[i][j];
  }

 private:
  const mfem::ParGridFunction* A_;
  const std::vector<const BHLaw*>& bh_;
  const mfem::Vector& nu_;
  bool secant_;
  const ShellMap& sh_;
  const Model3D::Impl* bg_;
};

// The reluctivity of the pickup problem in a design with an object-form B-H law: in the elements of such a law its
// small-signal tensor at the static field (small_signal.hpp: the tangent by default, the secant or reversible data by
// bh.small_signal; A == nullptr: no static field, zero bias); everywhere else what the secant NuTensorCoefficient gives
// (legacy laws keep the secant; without A the linear values).
class SmallSignalCoefficient : public mfem::MatrixCoefficient {
 public:
  SmallSignalCoefficient(const mfem::ParGridFunction* A, const std::vector<const BHLaw*>& bh,
                         const std::vector<const spec::Material*>& mat, const mfem::Vector& nu_attr, const ShellMap& sh,
                         const Model3D::Impl* bg = nullptr)
      : mfem::MatrixCoefficient(3), secant_(A, bh, nu_attr, true, sh, bg), A_(A), bh_(bh), mat_(mat), sh_(sh), bg_(bg) {}
  void Eval(mfem::DenseMatrix& K, mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip) override {
    const BHLaw* law = bh_[T.ElementNo];
    if (!law || !small_signal::object_law(*mat_[T.ElementNo]) || sh_.in(T)) {
      secant_.Eval(K, T, ip);
      return;
    }
    T.SetIntPoint(&ip);
    mfem::Vector B(3);
    B = 0.0;
    if (A_) A_->GetCurl(T, B);  // without a static solution: zero bias
    const double c[3] = {B(0), B(1), B(2)};
    double bb[3];
    const double* Bbg = nullptr;
    if (bg_) {
      background_at(*bg_, T, ip, bb);
      Bbg = bb;
    }
    double Kc[3][3];
    small_signal::tensor_3d(*mat_[T.ElementNo], *law, c, B.Norml2(), Bbg, Kc);
    K.SetSize(3);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) K(i, j) = Kc[i][j];
  }

 private:
  NuTensorCoefficient secant_;
  const mfem::ParGridFunction* A_;
  const std::vector<const BHLaw*>& bh_;
  const std::vector<const spec::Material*>& mat_;
  const ShellMap& sh_;
  const Model3D::Impl* bg_;
};

// ---------------------------------------------------------------- linear solver (AMS) options
// Settings of the AMS-preconditioned solves of the static/pickup 3D problems. The defaults are the ones
// validated in docs/validation/ams_robustness.md; each can be overridden from the environment so that
// benchmarks/ams_robustness.py can sweep them with one build. They are solver options only: within the
// solver tolerance the results must not depend on them.
double env_num(const char* name, double def) {
  const char* s = std::getenv(name);
  if (!s || !*s) return def;
  char* end = nullptr;
  const double v = std::strtod(s, &end);
  return end == s ? def : v;
}
struct SolverOpts {
  double gauge = -1;        // gauge mass eps_e = gauge * nu_e/h_e^2 (< 0: the default for the order)
  double theta = 0.5;       // AMG strength threshold inside AMS (hypre's default is 0.25)
  double tol = 1e-11;       // relative reduction of the preconditioned residual
  int global_gauge = 0;     // 1: one eps = gauge * nu0 / L^2 for the whole mesh (pre-fix behaviour, 1e-8)
  int h_vol = 0;            // 1: h_e = |element|^(1/3) instead of the smallest element width
  int ess_proj = 1;         // apply the preconditioner on the free DOFs only
  int cycle = 13;           // AMS cycle type
  int rlx = 2;              // AMS smoother type
  int amg_coarsen = 10;     // coarsening of the AMS AMG solves (10 HMIS; 8 PMIS, MFEM's choice on a GPU)
  int amg_relax = 8;        // relaxation of the AMS AMG solves (8 l1 hybrid symmetric GS; 18 l1-Jacobi, MFEM's GPU choice)
  int sweeps = 1;           // AMS smoother sweeps
  int agg = 0;              // aggressive-coarsening levels of the AMS AMG solves (MFEM's default is 1)
  int singular = 0;         // 1: AMS singular-problem mode (no beta Poisson matrix)
  int fgmres = 0;           // 1: FGMRES instead of PCG
  int reuse = 1;            // reuse the operator and the preconditioner between solves
  int maxit = 800;
  int print = 0;            // AMS/Krylov print level
  SolverOpts() {
    gauge = env_num("AXMP_GAUGE", gauge);
    theta = env_num("AXMP_AMS_THETA", theta);
    tol = env_num("AXMP_SOLVER_TOL", tol);
    global_gauge = static_cast<int>(env_num("AXMP_GAUGE_GLOBAL", global_gauge));
    h_vol = static_cast<int>(env_num("AXMP_GAUGE_HVOL", h_vol));
    ess_proj = static_cast<int>(env_num("AXMP_AMS_ESS_PROJ", ess_proj));
    cycle = env_int_checked("AXMP_AMS_CYCLE", cycle);
    rlx = env_int_checked("AXMP_AMS_RLX", rlx);
    amg_coarsen = env_int_checked("AXMP_AMS_AMG_COARSEN", amg_coarsen);
    amg_relax = env_int_checked("AXMP_AMS_AMG_RELAX", amg_relax);
    sweeps = env_int_checked("AXMP_AMS_SWEEPS", sweeps);
    agg = env_int_checked("AXMP_AMS_AGG", agg);
    singular = static_cast<int>(env_num("AXMP_AMS_SINGULAR", singular));
    fgmres = static_cast<int>(env_num("AXMP_SOLVER_FGMRES", fgmres));
    reuse = static_cast<int>(env_num("AXMP_SOLVER_REUSE", reuse));
    maxit = static_cast<int>(env_num("AXMP_SOLVER_MAXIT", maxit));
    print = static_cast<int>(env_num("AXMP_SOLVER_PRINT", print));
  }
  json to_json(double gauge_used) const {
    return {{"gauge", gauge_used}, {"gauge_global", global_gauge != 0},
            {"ams_theta", theta}, {"ams_cycle", cycle}, {"ams_agg_levels", agg}, {"ams_sweeps", sweeps},
            {"ams_smoother", rlx}, {"ams_amg_coarsen", amg_coarsen}, {"ams_amg_relax", amg_relax},
            {"essential_projection", ess_proj != 0},
            {"singular", singular != 0}, {"fgmres", fgmres != 0}, {"reuse", reuse != 0},
            {"tol", tol}, {"max_iterations", maxit}};
  }
};

// A vector coefficient given by a function of the element transformation and the integration point.
class FnVectorCoefficient : public mfem::VectorCoefficient {
 public:
  using Fn = std::function<void(mfem::ElementTransformation&, const mfem::IntegrationPoint&, double[3])>;
  explicit FnVectorCoefficient(Fn f) : mfem::VectorCoefficient(3), f_(std::move(f)) {}
  void Eval(mfem::Vector& V, mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip) override {
    double v[3];
    f_(T, ip, v);
    V.SetSize(3);
    for (int k = 0; k < 3; ++k) V(k) = v[k];
  }

 private:
  Fn f_;
};

// Per-element scalar: the gauge mass eps_e.
class ElemCoefficient : public mfem::Coefficient {
 public:
  explicit ElemCoefficient(std::vector<double> v) : v_(std::move(v)) {}
  double Eval(mfem::ElementTransformation& T, const mfem::IntegrationPoint&) override { return v_[T.ElementNo]; }

 private:
  std::vector<double> v_;
};

// A preconditioner applied on the free DOFs only. Eliminating essential DOFs leaves decoupled rows whose
// residual is zero throughout the iteration; a correction placed there by the preconditioner only adds a
// spurious, badly scaled component to the Krylov space.
class FreeDofSolver : public mfem::Solver {
 public:
  FreeDofSolver(mfem::Solver& pc, const mfem::Array<int>& ess)
      : mfem::Solver(pc.Height(), pc.Width()), pc_(pc), ess_(ess) {
    iterative_mode = false;
  }
  void SetOperator(const mfem::Operator&) override {}
  void Mult(const mfem::Vector& x, mfem::Vector& y) const override {
    xf_.SetSize(x.Size());
    xf_ = x;
    for (int i : ess_) xf_(i) = 0.0;
    pc_.Mult(xf_, y);
    for (int i : ess_) y(i) = 0.0;
  }

 private:
  mfem::Solver& pc_;
  const mfem::Array<int>& ess_;
  mutable mfem::Vector xf_;
};

// Unit period of a tree-gauge cochain: cotree values are integer multiples of the generator
// period. Values below 1e-6 of the largest are round-off from linear combinations and are ignored.
double unit_period(const std::vector<double>& h) {
  double vmax = 0;
  for (double v : h) vmax = std::max(vmax, std::fabs(v));
  double gmin = 0;
  for (double v : h)
    if (std::fabs(v) > 1e-6 * vmax && (gmin == 0 || std::fabs(v) < gmin)) gmin = std::fabs(v);
  return gmin;
}

// Geometric cut cochains for bodies of revolution about z: exact unit periods.
//  type 0 (azimuthal): signed crossings of the half-plane y = 0, x > 0 (positive towards +y).
//  type 1 (poloidal):  signed crossings of the plane z = zc restricted to rho < rho_mid (inner leg),
//                      positive towards +z; several zc are tried to avoid gaps.
// Only cochains that are closed on every face of the subset and not exact (nontrivial) are returned.
struct CutCochain {
  std::vector<double> h;
  int type;
};
// Local frame of a body of revolution: x' = R (x - o) with the axis direction mapped to +z.
struct AxisFrame {
  double o[3] = {0, 0, 0}, R[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  AxisFrame() = default;
  AxisFrame(const spec::Vec3& origin, const spec::Vec3& dir) {
    o[0] = origin.x;
    o[1] = origin.y;
    o[2] = origin.z;
    double z[3] = {dir.x, dir.y, dir.z};
    const double n = std::sqrt(z[0] * z[0] + z[1] * z[1] + z[2] * z[2]);
    for (double& v : z) v /= n;
    double t[3] = {1, 0, 0};  // any vector not parallel to z
    if (std::fabs(z[0]) > 0.9) t[0] = 0, t[1] = 1;
    double x[3] = {t[1] * z[2] - t[2] * z[1], t[2] * z[0] - t[0] * z[2], t[0] * z[1] - t[1] * z[0]};
    const double nx = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
    for (double& v : x) v /= nx;
    const double y[3] = {z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]};
    for (int k = 0; k < 3; ++k) R[0][k] = x[k], R[1][k] = y[k], R[2][k] = z[k];
  }
  void map(const double* p, double* q) const {
    const double d[3] = {p[0] - o[0], p[1] - o[1], p[2] - o[2]};
    for (int i = 0; i < 3; ++i) q[i] = R[i][0] * d[0] + R[i][1] * d[1] + R[i][2] * d[2];
  }
};

std::vector<CutCochain> geometric_cuts(const mfem::Mesh& m, const std::vector<char>& in,
                                       const AxisFrame& frame = AxisFrame()) {
  const int ned = m.GetNEdges();
  // vertex coordinates in the body's frame (its axis along z)
  std::vector<double> X(3 * m.GetNV());
  for (int v = 0; v < m.GetNV(); ++v) frame.map(m.GetVertex(v), &X[3 * v]);
  mfem::Array<int> a, o;
  std::vector<char> edge_in(ned, 0);
  std::set<int> faces;
  double rmin = 1e300, rmax = 0, zmin = 1e300, zmax = -1e300;
  for (int e = 0; e < m.GetNE(); ++e) {
    if (!in[e]) continue;
    m.GetElementEdges(e, a, o);
    for (int x : a) edge_in[x] = 1;
    m.GetElementFaces(e, a, o);
    faces.insert(a.begin(), a.end());
    m.GetElementVertices(e, a);
    for (int v : a) {
      const double* x = &X[3 * v];
      double r = std::hypot(x[0], x[1]);
      rmin = std::min(rmin, r);
      rmax = std::max(rmax, r);
      zmin = std::min(zmin, x[2]);
      zmax = std::max(zmax, x[2]);
    }
  }
  auto closed = [&](const std::vector<double>& h) {
    double nz = 0;
    for (double v : h) nz += std::fabs(v);
    if (nz == 0) return false;
    mfem::Array<int> fe, fo;
    for (int f : faces) {
      const_cast<mfem::Mesh&>(m).GetFaceEdges(f, fe, fo);
      double sum = 0;
      for (int k = 0; k < fe.Size(); ++k) sum += fo[k] * h[fe[k]];
      if (std::fabs(sum) > 1e-9) return false;
    }
    return true;
  };
  // exact (cohomologically trivial) cochains are dh = h for a vertex potential: integrate h along a
  // spanning forest of the body's edges and compare on every edge
  auto exact = [&](const std::vector<double>& h) {
    const int nv = m.GetNV();
    std::vector<std::vector<std::pair<int, int>>> adj(nv);  // (neighbour, signed edge index + 1)
    mfem::Array<int> ev;
    for (int ed = 0; ed < ned; ++ed) {
      if (!edge_in[ed]) continue;
      m.GetEdgeVertices(ed, ev);
      adj[ev[0]].push_back({ev[1], ed + 1});
      adj[ev[1]].push_back({ev[0], -(ed + 1)});
    }
    std::vector<double> phi(nv, 0.0);
    std::vector<char> seen(nv, 0);
    for (int s0 = 0; s0 < nv; ++s0) {
      if (seen[s0] || adj[s0].empty()) continue;
      seen[s0] = 1;
      std::vector<int> st{s0};
      while (!st.empty()) {
        int v = st.back();
        st.pop_back();
        for (auto [w, se] : adj[v]) {
          if (seen[w]) continue;
          seen[w] = 1;
          phi[w] = phi[v] + (se > 0 ? h[se - 1] : -h[-se - 1]);
          st.push_back(w);
        }
      }
    }
    for (int ed = 0; ed < ned; ++ed) {
      if (!edge_in[ed]) continue;
      m.GetEdgeVertices(ed, ev);
      if (std::fabs(h[ed] - (phi[ev[1]] - phi[ev[0]])) > 1e-9) return false;
    }
    return true;
  };
  auto nontrivial = [&](const std::vector<double>& h) { return closed(h) && !exact(h); };
  std::vector<CutCochain> out;
  // azimuthal
  {
    std::vector<double> h(ned, 0.0);
    for (int ed = 0; ed < ned; ++ed) {
      if (!edge_in[ed]) continue;
      m.GetEdgeVertices(ed, a);
      const double *p0 = &X[3 * a[0]], *p1 = &X[3 * a[1]];
      if ((p0[1] < 0) == (p1[1] < 0)) continue;
      double t = p0[1] / (p0[1] - p1[1]);
      double xc = p0[0] + t * (p1[0] - p0[0]);
      if (xc > 0) h[ed] = p1[1] > p0[1] ? 1.0 : -1.0;
    }
    if (nontrivial(h)) out.push_back({h, 0});
  }
  // poloidal (inner leg), trying several heights
  const double rmid = 0.5 * (rmin + rmax);
  for (double frac : {0.5, 0.3, 0.7, 0.4, 0.6, 0.2, 0.8}) {
    const double zc = zmin + frac * (zmax - zmin);
    std::vector<double> h(ned, 0.0);
    for (int ed = 0; ed < ned; ++ed) {
      if (!edge_in[ed]) continue;
      m.GetEdgeVertices(ed, a);
      const double *p0 = &X[3 * a[0]], *p1 = &X[3 * a[1]];
      if ((p0[2] < zc) == (p1[2] < zc)) continue;
      double t = (zc - p0[2]) / (p1[2] - p0[2]);
      double xc = p0[0] + t * (p1[0] - p0[0]), yc = p0[1] + t * (p1[1] - p0[1]);
      if (std::hypot(xc, yc) < rmid) h[ed] = p1[2] > p0[2] ? 1.0 : -1.0;
    }
    if (nontrivial(h)) {
      out.push_back({h, 1});
      break;
    }
  }
  return out;
}

// A curved (second-order) element is invalid when its Jacobian determinant is not positive, or nearly
// degenerate, at the order-6 quadrature points: min det J <= 1e-3 max |det J|.
bool curved_element_invalid(mfem::Mesh& sm, int e) {
  mfem::ElementTransformation* T = sm.GetElementTransformation(e);
  const auto& ir = mfem::IntRules.Get(sm.GetElementBaseGeometry(e), 6);
  double emin = 1e300, emax = 0;
  for (int q = 0; q < ir.GetNPoints(); ++q) {
    T->SetIntPoint(&ir.IntPoint(q));
    const double w = T->Weight();
    emin = std::min(emin, w);
    emax = std::max(emax, std::fabs(w));
  }
  return !(emin > 1e-3 * emax);
}

// The two terminals of a current port. A port may consist of several disjoint gap pieces fed in parallel (a
// distributed port, e.g. readout modules spread along a slit): every face-connected piece must touch conductors on
// exactly two separate face patches. In every piece the patch further along `toward` is terminal 1 (V = 0) and the
// other terminal 0 (V = 1), so that the current crosses every piece along `toward`; for one piece this is the
// orientation rule of a single gap. The conduction solve then splits the total current between the pieces by their
// conductance G_k: with w = G / sum(G), the port sees Z = w^T Z_pieces w (Z_pieces: the pieces as separate ports).
// That equals an ideal common bus 1 / (1^T Z_pieces^-1 1) only when a symmetry of the structure permutes the pieces
// (identical AND symmetrically placed); in MQS the split always gives L >= L_bus (docs/design_format.md).
struct PortPiece {
  std::array<double, 3> centroid{};    // mean of its two terminal-patch centroids
  std::array<double, 3> crossing{};    // terminal-0 -> terminal-1 patch centroids: the current direction
  double cos_toward = 0;               // |cos| of the angle between that crossing and `toward`
};
struct PortTerminals {
  std::map<int, int> patch;     // serial terminal face -> patch
  std::map<int, int> terminal;  // serial terminal face -> 0 (V = 1) or 1 (V = 0)
  std::map<int, int> piece_of;  // serial port element -> piece
  std::vector<PortPiece> piece;
  std::vector<std::string> warnings;
  int pieces = 0;
  int patches = 0;
};

// strict: `toward` must separate the two terminals (always for RF ports; the MQS pickup port may be oriented later by
// the sign of Psi). A distributed port always needs it, since each piece is oriented separately.
PortTerminals port_terminals(mfem::Mesh& sm, const std::vector<int>& ser_attr, int pattr,
                             const std::vector<int>& tfaces, const spec::Vec3& toward, const std::string& path,
                             bool strict) {
  PortTerminals out;
  mfem::Array<int> fcs, ori;
  std::map<int, int> piece;  // port element -> piece
  for (int e0 = 0; e0 < sm.GetNE(); ++e0) {
    if (ser_attr[e0] != pattr || piece.count(e0)) continue;
    std::vector<int> pending{e0};
    piece[e0] = out.pieces;
    while (!pending.empty()) {
      const int e = pending.back();
      pending.pop_back();
      sm.GetElementFaces(e, fcs, ori);
      for (int face : fcs) {
        int e1, e2;
        sm.GetFaceElements(face, &e1, &e2);
        const int other = e1 == e ? e2 : e1;
        if (other >= 0 && ser_attr[other] == pattr && !piece.count(other)) {
          piece[other] = out.pieces;
          pending.push_back(other);
        }
      }
    }
    ++out.pieces;
  }
  AXMP_REQUIRE(out.pieces > 0, "current-port region has no mesh elements", path);
  // terminal patches: the terminal faces grouped by edge adjacency
  std::map<int, std::vector<int>> edge_faces;
  mfem::Array<int> fed, fo;
  for (int f : tfaces) {
    sm.GetFaceEdges(f, fed, fo);
    for (int ed : fed) edge_faces[ed].push_back(f);
  }
  for (int f0 : tfaces) {
    if (out.patch.count(f0)) continue;
    std::vector<int> st{f0};
    out.patch[f0] = out.patches;
    while (!st.empty()) {
      const int f = st.back();
      st.pop_back();
      sm.GetFaceEdges(f, fed, fo);
      for (int ed : fed)
        for (int g : edge_faces[ed])
          if (!out.patch.count(g)) {
            out.patch[g] = out.patches;
            st.push_back(g);
          }
    }
    ++out.patches;
  }
  // each patch belongs to the piece of the port element beside it; vertex centroids for the orientation
  std::vector<int> piece_of_patch(out.patches, -1);
  std::vector<std::array<double, 4>> cent(out.patches, std::array<double, 4>{0, 0, 0, 0});
  for (const auto& [f, p] : out.patch) {
    int e1, e2;
    sm.GetFaceElements(f, &e1, &e2);
    const int pe = (e1 >= 0 && ser_attr[e1] == pattr) ? e1 : e2;
    const int pc = piece.at(pe);
    AXMP_REQUIRE(piece_of_patch[p] < 0 || piece_of_patch[p] == pc, "a current-port terminal patch spans two port pieces",
                path, "Separate the pieces of a distributed port by more than one element.");
    piece_of_patch[p] = pc;
    mfem::Array<int> fv;
    sm.GetFaceVertices(f, fv);
    for (int v : fv) {
      const double* xv = sm.GetVertex(v);
      for (int i = 0; i < 3; ++i) cent[p][i] += xv[i];
      cent[p][3] += 1.0;
    }
  }
  std::vector<std::vector<int>> patches_of_piece(out.pieces);
  for (int p = 0; p < out.patches; ++p)
    if (piece_of_patch[p] >= 0) patches_of_piece[piece_of_patch[p]].push_back(p);
  const double tw[3] = {toward.x, toward.y, toward.z};
  const double twn = std::sqrt(tw[0] * tw[0] + tw[1] * tw[1] + tw[2] * tw[2]);
  const bool multi = out.pieces > 1;
  AXMP_REQUIRE(!multi || twn > 0, strcat("a distributed port (", out.pieces, " pieces) needs `toward`"), path,
              "Give toward along the physical current direction across the gaps; each piece is oriented by it.");
  std::vector<int> term_of_patch(out.patches, 0);
  out.piece.resize(out.pieces);
  auto at = [](const std::array<double, 4>& c, int i) { return c[i] / c[3]; };
  for (int c = 0; c < out.pieces; ++c) {
    const auto& pp = patches_of_piece[c];
    std::array<double, 3> pc{0, 0, 0};  // where the piece is, for the messages
    for (int p : pp)
      for (int i = 0; i < 3; ++i) pc[i] += at(cent[p], i) / pp.size();
    const std::string where = multi ? strcat(" in piece ", c + 1, " of ", out.pieces, " near (", pc[0], ", ", pc[1],
                                             ", ", pc[2], ") m")
                                    : std::string();
    AXMP_REQUIRE(pp.size() == 2,
                strcat("the readout port must touch conductors on exactly two separate faces (found ", pp.size(),
                       where, ")"),
                path, "The port region should fill the gap between two conductor faces (e.g. a slit or neck).");
    double sep[3], dir = 0, sn = 0;
    for (int i = 0; i < 3; ++i) {
      sep[i] = at(cent[pp[1]], i) - at(cent[pp[0]], i);
      dir += sep[i] * tw[i];
      sn += sep[i] * sep[i];
    }
    sn = std::sqrt(sn);
    const double cosv = (twn > 0 && sn > 0) ? std::fabs(dir) / (twn * sn) : 0.0;
    if (multi)  // the relative orientation of the pieces is physics: demand a clear projection on toward
      AXMP_REQUIRE(cosv >= 0.5,
                  strcat("the pieces of a distributed port must all be crossed roughly along toward: piece ", c + 1,
                         " of ", out.pieces, " near (", pc[0], ", ", pc[1], ", ", pc[2], ") m is crossed along (",
                         sep[0], ", ", sep[1], ", ", sep[2], ") m, ",
                         std::acos(std::min(cosv, 1.0)) * 180 / M_PI, " degrees from toward"),
                  path, "Gaps crossed in different directions need separate fullwave.ports (one toward each).");
    else
      AXMP_REQUIRE(!strict || (twn > 0 && std::fabs(dir) > 1e-12 * twn),
                  "toward is perpendicular to the separation of the two port terminals", path,
                  "Choose toward approximately along the physical current direction across the gap.");
    term_of_patch[pp[0]] = dir < 0 ? 1 : 0;  // the patch further along toward is terminal 1 (V = 0); dir 0: as found
    term_of_patch[pp[1]] = 1 - term_of_patch[pp[0]];
    const double s = term_of_patch[pp[0]] == 0 ? 1.0 : -1.0;
    out.piece[c] = {pc, {s * sep[0], s * sep[1], s * sep[2]}, cosv};
  }
  if (multi) {
    // One global toward cannot follow a gap whose crossing direction turns around the device (a radial gap: pieces
    // at 0 and 180 degrees are both aligned with toward = x but carry current outward and inward). Compare the
    // crossings in the local cylindrical frame about the z axis and warn when the pieces disagree.
    std::set<std::pair<int, int>> dominant;
    for (const auto& p : out.piece) {
      const double rho = std::hypot(p.centroid[0], p.centroid[1]);
      if (rho <= 0) continue;
      const double rx = p.centroid[0] / rho, ry = p.centroid[1] / rho;
      const double comp[3] = {p.crossing[0] * rx + p.crossing[1] * ry, -p.crossing[0] * ry + p.crossing[1] * rx,
                              p.crossing[2]};
      int k = 0;
      for (int i = 1; i < 3; ++i)
        if (std::fabs(comp[i]) > std::fabs(comp[k])) k = i;
      dominant.insert({k, comp[k] > 0 ? 1 : -1});
    }
    if (dominant.size() > 1)
      out.warnings.push_back(strcat(
          path, ": the pieces of the distributed port are crossed in different directions in the local (r, phi, z) "
          "frame about the z axis; with one global toward some may carry current in the opposite sense. Check the "
          "port's `pieces` diagnostics, or use separate fullwave.ports."));
  }
  for (const auto& [f, p] : out.patch) out.terminal[f] = term_of_patch[p];
  out.piece_of = std::move(piece);
  return out;
}

// Pieces of a distributed port that bridge two different conductor bodies must all connect them the same way round:
// no body may be terminal 0 of one piece and terminal 1 of another. (Pieces within one body, a slit in one
// conductor, carry no such information.) face_body: serial terminal face -> conductor body.
void check_piece_pairing(const PortTerminals& pt, const std::map<int, int>& face_body, mfem::Mesh& sm,
                         const std::vector<int>& ser_attr, int pattr, const std::string& path) {
  if (pt.pieces < 2) return;
  std::vector<std::array<int, 2>> pb(pt.pieces, std::array<int, 2>{-2, -2});  // per piece: body of terminal 0, 1
  for (const auto& [f, p] : pt.patch) {
    int e1, e2;
    sm.GetFaceElements(f, &e1, &e2);
    const int pe = (e1 >= 0 && ser_attr[e1] == pattr) ? e1 : e2;
    pb[pt.piece_of.at(pe)][pt.terminal.at(f)] = face_body.at(f);
  }
  std::set<int> as0, as1;
  for (const auto& b : pb)
    if (b[0] != b[1]) {
      as0.insert(b[0]);
      as1.insert(b[1]);
    }
  for (int b : as0)
    AXMP_REQUIRE(!as1.count(b), "the pieces of a distributed port connect two conductor bodies in opposite senses",
                path, "Orient every piece the same way round with toward, or use separate fullwave.ports.");
}

// The current carried by each piece of a port, I_k = int_piece |grad V|^2 (sigma = 1, local sums reduced here), as
// the port's `pieces` diagnostics; warnings for a sliver-like piece and for an unequal split, which is not a bus.
json port_pieces_json(const PortTerminals& pt, std::vector<double> Ik, double Iraw, const std::string& region,
                      std::vector<std::string>& warn) {
  allsum(Ik.data(), static_cast<int>(Ik.size()));
  json out = json::array();
  double fmin = 1, fmax = 0;
  for (int c = 0; c < pt.pieces; ++c) {
    const double fr = Ik[c] / Iraw;
    fmin = std::min(fmin, fr);
    fmax = std::max(fmax, fr);
    const PortPiece& p = pt.piece[c];
    out.push_back({{"centroid_m", p.centroid}, {"crossing_m", p.crossing}, {"cos_toward", p.cos_toward},
                   {"current_fraction", fr}});
    if (pt.pieces > 1 && fr < 0.01)
      warn.push_back(strcat("port '", region, "': piece ", c + 1, " near (", p.centroid[0], ", ", p.centroid[1], ", ",
                            p.centroid[2], ") m carries ", 100 * fr, " % of the current (a sliver of the region?)"));
  }
  if (pt.pieces > 1 && fmax > 1.01 * fmin)
    warn.push_back(strcat("port '", region, "': its ", pt.pieces, " pieces carry unequal currents (fractions ", fmin,
                          " to ", fmax, "). The current is split by conductance, which equals an ideal common bus "
                          "only when a symmetry permutes the pieces; in MQS the split gives L >= L_bus."));
  return out;
}

}  // namespace


// Surface (lumped) readout port of an imported mesh (pickup.port_boundary; docs/comsol_import.md).
// The port is a set of mesh faces (a boundary group of type "port" in mesh.info_file, e.g. a COMSOL Lumped Port
// boundary).  Its terminals are the two connected chains of port-face boundary edges that lie on PEC (an edge
// of a PEC boundary group or of a PEC element).  The readout current I flows across the faces as a uniform
// surface current K = (I/w) e, with w the terminal length (mean of the two chains) and e the unit tangent of
// each face closest to the terminal-to-terminal direction (oriented along pickup.toward).  This is COMSOL's
// "Uniform" lumped port: V = (1/w) int_S E . e dS = -(1/I) int_S E . K dS, so Z = V/I by reciprocity.
// The source vector int_S K . N dS replaces the volume-port vector int J . N dV in the full-wave analysis.
namespace {
class SurfacePortK : public mfem::VectorCoefficient {
 public:
  SurfacePortK(const double t[3], double K0) : mfem::VectorCoefficient(3), K0_(K0) { for (int i = 0; i < 3; ++i) t_[i] = t[i]; }
  void Eval(mfem::Vector& K, mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip) override {
    K.SetSize(3);
    T.SetIntPoint(&ip);
    mfem::Vector n(3);
    mfem::CalcOrtho(T.Jacobian(), n);
    const double nn = n.Norml2();
    double e[3] = {t_[0], t_[1], t_[2]};
    if (nn > 0) {
      const double tn = (t_[0] * n(0) + t_[1] * n(1) + t_[2] * n(2)) / (nn * nn);
      for (int i = 0; i < 3; ++i) e[i] -= tn * n(i);
    }
    const double en = std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
    for (int i = 0; i < 3; ++i) K(i) = en > 0 ? K0_ * e[i] / en : 0.0;
  }
 private:
  double t_[3];
  double K0_;
};
}  // namespace

void prepare_surface_port(Model3D::Impl& P, const spec::Design& d, json& warnings) {
  const std::string path = "/pickup/port_boundary";
  const std::string name = d.pickup->port_boundary;
  auto& fes = *P.fes;
  mfem::Mesh& sm = *P.serial;
  int pattr = -1;
  std::set<int> pec_attrs;
  for (const auto& g : P.mesh_info.value("boundary_groups", json::array())) {
    const std::string type = g.value("type", std::string());
    // terminals: PEC or impedance (finite-conductivity) conductor boundaries
    if (type == "pec" || type == "impedance") pec_attrs.insert(g.at("attr").get<int>());
    if (g.value("name", std::string()) == name) {
      AXMP_REQUIRE(type == "port", "boundary group '" + name + "' has type '" + type + "', not \"port\"", path);
      pattr = g.at("attr").get<int>();
    }
  }
  AXMP_REQUIRE(pattr > 0, "pickup.port_boundary '" + name + "' is not a boundary group of mesh.info_file", path,
              "List it in boundary_groups as {\"name\": ..., \"attr\": ..., \"type\": \"port\"}.");
  // port faces and their edges (serial mesh: the same on every rank)
  std::vector<int> pbe;
  std::map<int, int> edge_use;
  mfem::Array<int> ed, eo;
  for (int i = 0; i < sm.GetNBE(); ++i) {
    if (sm.GetBdrAttribute(i) != pattr) continue;
    pbe.push_back(i);
    sm.GetBdrElementEdges(i, ed, eo);
    for (int e : ed) ++edge_use[e];
  }
  AXMP_REQUIRE(!pbe.empty(), "port boundary group '" + name + "' has no faces in the mesh", path);
  std::set<int> pec_edges;
  for (int i = 0; i < sm.GetNBE(); ++i) {
    if (!pec_attrs.count(sm.GetBdrAttribute(i))) continue;
    sm.GetBdrElementEdges(i, ed, eo);
    for (int e : ed) pec_edges.insert(e);
  }
  for (int e = 0; e < sm.GetNE(); ++e) {
    auto it = P.region_of_attr.find(P.ser_attr[e]);
    const auto* region = it == P.region_of_attr.end() ? nullptr : d.find_region(it->second);
    if (!region) continue;
    const auto kind = d.materials.at(region->material).kind;
    if (kind != spec::MaterialKind::Conductor && kind != spec::MaterialKind::Superconductor) continue;
    sm.GetElementEdges(e, ed, eo);
    for (int x : ed) pec_edges.insert(x);
  }
  // terminal edges: on the outline of the port (used by one port face) and on PEC
  std::vector<int> tedges;
  for (auto& [e, n] : edge_use)
    if (n == 1 && pec_edges.count(e)) tedges.push_back(e);
  // chains (connected through shared vertices)
  std::map<int, std::vector<int>> vert_edges;
  mfem::Array<int> ev;
  for (int e : tedges) {
    sm.GetEdgeVertices(e, ev);
    for (int v : ev) vert_edges[v].push_back(e);
  }
  std::map<int, int> chain;
  int nchain = 0;
  for (int e0 : tedges) {
    if (chain.count(e0)) continue;
    std::vector<int> st{e0};
    chain[e0] = nchain;
    while (!st.empty()) {
      const int e = st.back();
      st.pop_back();
      sm.GetEdgeVertices(e, ev);
      for (int v : ev)
        for (int g : vert_edges[v])
          if (!chain.count(g)) { chain[g] = nchain; st.push_back(g); }
    }
    ++nchain;
  }
  AXMP_REQUIRE(nchain == 2, strcat("the surface port must meet PEC along exactly two separate edge chains (found ",
                                  nchain, ")"), path,
              "A Uniform lumped port is a face between two conductors; check the PEC groups next to the port faces.");
  double len[2] = {0, 0}, cen[2][3] = {{0, 0, 0}, {0, 0, 0}};
  for (auto& [e, c] : chain) {
    sm.GetEdgeVertices(e, ev);
    const double *a = sm.GetVertex(ev[0]), *b = sm.GetVertex(ev[1]);
    const double l = std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));
    len[c] += l;
    for (int i = 0; i < 3; ++i) cen[c][i] += 0.5 * l * (a[i] + b[i]);
  }
  for (int c = 0; c < 2; ++c) for (int i = 0; i < 3; ++i) cen[c][i] /= len[c];
  double t[3], tl = 0, tw = 0;
  const double tow[3] = {d.pickup->toward.x, d.pickup->toward.y, d.pickup->toward.z};
  for (int i = 0; i < 3; ++i) { t[i] = cen[1][i] - cen[0][i]; tl += t[i] * t[i]; tw += t[i] * tow[i]; }
  tl = std::sqrt(tl);
  AXMP_REQUIRE(tl > 0, "the two port terminals coincide", path);
  const double tow_norm = std::sqrt(tow[0] * tow[0] + tow[1] * tow[1] + tow[2] * tow[2]);
  if (tow_norm > 0) {
    AXMP_REQUIRE(std::fabs(tw) > 1e-6 * tl * tow_norm, "toward is perpendicular to the separation of the two port terminals",
                path, "Choose toward approximately along the physical current direction across the port.");
    if (tw < 0) for (double& x : t) x = -x;
  }
  for (double& x : t) x /= tl;
  double area = 0;
  for (int i : pbe) {  // straight-sided triangles (vertex positions)
    mfem::Array<int> bv;
    sm.GetBdrElementVertices(i, bv);
    AXMP_REQUIRE(bv.Size() == 3, "surface ports need triangular faces", path);
    const double *a0 = sm.GetVertex(bv[0]), *a1 = sm.GetVertex(bv[1]), *a2 = sm.GetVertex(bv[2]);
    const double u[3] = {a1[0] - a0[0], a1[1] - a0[1], a1[2] - a0[2]}, v[3] = {a2[0] - a0[0], a2[1] - a0[1], a2[2] - a0[2]};
    const double c[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
    area += 0.5 * std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
  }
  const double w = 0.5 * (len[0] + len[1]);
  const double rect = area / (w * tl);
  AXMP_REQUIRE(std::fabs(len[0] - len[1]) <= 0.05 * w && std::fabs(rect - 1) <= 0.05,
              strcat("surface port '", name, "': terminal lengths ", len[0], " and ", len[1], " m, area/(w h) = ", rect,
                     "; the uniform-current feed needs a rectangular port between two parallel PEC edges"), path,
              "Check that only the two opposite edges of the port touch PEC (a side edge on PEC merges into a terminal).");
  if (std::fabs(len[0] - len[1]) > 0.005 * w || std::fabs(rect - 1) > 0.005)
    warnings.push_back(strcat("surface port '", name, "': terminal lengths ", len[0], " and ", len[1], " m, area/(w h) = ",
                              rect, " (not exactly rectangular)"));
  const double K0 = P.I_pick / w;
  SurfacePortK K(t, K0);
  mfem::ParMesh& pm = *P.pmesh;
  mfem::Array<int> marker(pm.bdr_attributes.Size() ? pm.bdr_attributes.Max() : 0);
  marker = 0;
  AXMP_REQUIRE(pattr <= marker.Size(), "internal: port attribute exceeds the mesh boundary attributes", path);
  marker[pattr - 1] = 1;
  mfem::ParLinearForm l(&fes);
  l.AddBoundaryIntegrator(new mfem::VectorFEDomainLFIntegrator(K), marker);
  l.Assemble();
  P.port_surface_J = std::make_unique<mfem::Vector>(fes.GetTrueVSize());
  l.ParallelAssemble(*P.port_surface_J);
  P.port_diagnostics = {{"boundary", name}, {"attr", pattr}, {"faces", pbe.size()}, {"terminal_patches", nchain},
                        {"terminal_lengths_m", {len[0], len[1]}}, {"width_m", w}, {"length_m", tl}, {"area_m2", area},
                        {"area_over_width_times_length", rect}, {"direction", {t[0], t[1], t[2]}},
                        {"normalization_current_A", P.I_pick}, {"toward", {tow[0], tow[1], tow[2]}},
                        {"feed", "uniform surface current between the two PEC edges (COMSOL Uniform lumped port)"}};
}

// Explicit RF-only path: capacitor components need not have a magnetostatic
// pickup return. All old MQS/topological behavior remains in the normal path.
void prepare_rf_ports(Model3D::Impl& P,const spec::Design& d,const SolveOptions& o,json& warnings) {
  auto& pm=*P.pmesh;auto& fes=*P.fes;
  const int ne=pm.GetNE(),nser=P.serial->GetNE(),max_attr=pm.attributes.Max();
  int nb=0;
  auto body_rf_ser=bodies_of(*P.serial,[&](int e) {
    auto i=P.region_of_attr.find(P.ser_attr[e]);
    const auto* region=i==P.region_of_attr.end()?nullptr:d.find_region(i->second);
    if(!region) return false;
    auto kind=d.materials.at(region->material).kind;
    return kind==spec::MaterialKind::Conductor || kind==spec::MaterialKind::Superconductor;
  },nb);
  P.body_rf.assign(ne,-1);P.body_static.assign(ne,-1);
  for(int e=0;e<ne;++e) P.body_rf[e]=body_rf_ser[P.loc2ser[e]];
  P.I_pick=o.pickup_current;
  mfem::Vector b(fes.GetTrueVSize());b=0.0;
    auto prepare_port = [&](const std::string& region, const spec::Vec3& toward,
                            Model3D::Impl::ExtraPort* extra, mfem::Vector& source) {
    const bool primary = extra == nullptr;
    const std::string path = primary ? "/pickup/port" : "/fullwave/ports/" + extra->name;
    const int pattr = P.attr_of_region.at(region);
    auto& h1c_store = primary ? P.port_h1c : extra->h1c;
    auto& h1_store = primary ? P.port_h1 : extra->h1;
    auto& V_store = primary ? P.port_V : extra->V;
    auto& diagnostics = primary ? P.port_diagnostics : extra->diagnostics;
    // A terminal is a connected patch on a retained conductor or a named PEC boundary.
    // PMC faces are never terminals. Hole-body identity survives volume removal.
    mfem::Mesh& sm = *P.serial;
    std::vector<int> tfaces;
    std::map<int,int> terminal_body;
    std::map<int,int> boundary_identity;
    std::set<int> pec_attrs;
    for (const auto& group:P.mesh_info.value("boundary_groups",json::array())) {
      const std::string gty = group.value("type",std::string());
      if(gty=="pec" || gty=="impedance") pec_attrs.insert(group.at("attr").get<int>());  // conductor walls
    }
    for(int i=0;i<sm.GetNBE();++i) {
      const int attr=sm.GetBdrAttribute(i);
      if(pec_attrs.count(attr)) boundary_identity[sm.GetBdrElementFaceIndex(i)]=-1-attr;
    }
    mfem::Array<int> fcs, ori;
    for (int e = 0; e < nser; ++e) {
      if (P.ser_attr[e] != pattr) continue;
      sm.GetElementFaces(e, fcs, ori);
      for (int f : fcs) {
        int e1, e2;
        sm.GetFaceElements(f, &e1, &e2);
        int other = e1 == e ? e2 : e1;
        if (other >= 0 && body_rf_ser[other] >= 0) {tfaces.push_back(f);terminal_body[f]=body_rf_ser[other];}
        else if(other<0 && boundary_identity.count(f)) {tfaces.push_back(f);terminal_body[f]=boundary_identity.at(f);}
      }
    }
    // one or more gap pieces, each with two terminal patches oriented by `toward` (port_terminals)
    const PortTerminals pt = port_terminals(sm, P.ser_attr, pattr, tfaces, toward, path, true);
    const int npatch = pt.patches;
    {
      std::map<int, std::set<int>> patch_bodies;  // every terminal patch must touch exactly one conductor body
      std::set<int> tb[2];
      for (const auto& [f, p] : pt.patch) {
        patch_bodies[p].insert(terminal_body.at(f));
        tb[pt.terminal.at(f)].insert(terminal_body.at(f));
      }
      for (const auto& [p, bodies_p] : patch_bodies)
        AXMP_REQUIRE(bodies_p.size() == 1, "each current-port terminal must touch exactly one connected conductor body",
                    path);
      // No DC return is required for an RF-only capacitor component. The
      // displacement current and any external load close the RF circuit.
      // [bodies of the V = 1 terminal, bodies of the V = 0 terminal]; nested lists when a terminal touches several
      diagnostics["terminal_body_ids"] =
          (tb[0].size() == 1 && tb[1].size() == 1)
              ? json{*tb[0].begin(), *tb[1].begin()}
              : json{json(std::vector<int>(tb[0].begin(), tb[0].end())),
                     json(std::vector<int>(tb[1].begin(), tb[1].end()))};
      check_piece_pairing(pt, terminal_body, sm, P.ser_attr, pattr, path);
      for (const auto& w : pt.warnings) warnings.push_back(w);
    }
    // conduction solve in the port: V = 1 on terminal 0, 0 on terminal 1 (kept for the full-wave analysis)
    h1c_store = std::make_unique<mfem::H1_FECollection>(P.order, 3);
    h1_store = std::make_unique<mfem::ParFiniteElementSpace>(&pm, h1c_store.get());
    mfem::ParFiniteElementSpace& h1 = *h1_store;
    mfem::Vector sig(max_attr);
    sig = 0.0;
    sig(pattr - 1) = 1.0;
    mfem::PWConstCoefficient sigma(sig);
    mfem::ParBilinearForm k(&h1);
    k.AddDomainIntegrator(new mfem::DiffusionIntegrator(sigma, &port_feed_rule(P.order)));
    k.Assemble();
    V_store = std::make_unique<mfem::ParGridFunction>(&h1);
    mfem::ParGridFunction& V = *V_store;
    V = 0.0;
    // port and terminal DOFs: local element faces correspond to the serial ones in element-face order
    // (the partitioned elements keep the serial vertex order); markers are OR-synchronized across ranks
    mfem::Array<int> in_port(h1.GetVSize()), term0(h1.GetVSize()), term1(h1.GetVSize());
    in_port = 0;
    term0 = 0;
    term1 = 0;
    mfem::Array<int> dofs, lf, lo;
    for (int e = 0; e < ne; ++e) {
      if (pm.GetAttribute(e) != pattr) continue;
      h1.GetElementDofs(e, dofs);
      for (int dd : dofs) in_port[dd] = 1;
      pm.GetElementFaces(e, lf, lo);
      sm.GetElementFaces(P.loc2ser[e], fcs, ori);
      for (int k = 0; k < fcs.Size(); ++k) {
        auto it = pt.terminal.find(fcs[k]);
        if (it == pt.terminal.end()) continue;
        h1.GetFaceDofs(lf[k], dofs);
        for (int dd : dofs) (it->second == 0 ? term0 : term1)[dd] = 1;
      }
    }
    h1.Synchronize(in_port);
    h1.Synchronize(term0);
    h1.Synchronize(term1);
    // terminal values: port_terminals made terminal 1 the side further along `toward` in every piece, so the
    // current J = -sigma grad V (normalized below to a positive I_pick) flows along `toward`
    const double v0 = 1.0, v1 = 0.0;
    std::vector<char> essv(h1.GetVSize(), 0);
    for (int i = 0; i < h1.GetVSize(); ++i) {
      if (term0[i]) { essv[i] = 1; V(i) = v0; }
      if (term1[i]) { essv[i] = 1; V(i) = v1; }
    }
    mfem::Array<int> ess_h1;
    for (int i = 0; i < h1.GetVSize(); ++i) {
      if (!in_port[i] || essv[i]) {
        int t = h1.GetLocalTDofNumber(i);
        if (t >= 0) ess_h1.Append(t);
      }
    }
    mfem::ParLinearForm zb(&h1);
    zb.Assemble();
    zb = 0.0;
    mfem::OperatorPtr Kop;
    mfem::Vector X, B;
    keep_eliminated_rows(k, ess_h1);  // the DOFs outside the port: zero rows (hypre on a GPU would drop them)
    k.FormLinearSystem(ess_h1, V, zb, Kop, X, B);
    mfem::HypreBoomerAMG amg(*Kop.As<mfem::HypreParMatrix>());
    amg.SetPrintLevel(0);
    mfem::HyprePCG pcg(*Kop.As<mfem::HypreParMatrix>());
    pcg.SetTol(1e-12);
    pcg.SetMaxIter(500);
    pcg.SetPrintLevel(0);
    pcg.SetPreconditioner(amg);
    pcg.Mult(B, X);
    int port_its = 0;
    pcg.GetNumIterations(port_its);
    if (port_its >= 500)
      warnings.push_back("readout port: the conduction solve reached its iteration cap." + worst_elements_note(P));
    // Refine to the rounding floor. J = -grad V enters the full-wave right-hand side, and its discrete divergence
    // at the free port nodes is this solve's residual; at low frequency the field amplifies that charge by about
    // (k h)^-2 (a 1.2e-14 relative residual gave a 12 % error in a port's electric energy at 100 Hz).
    int refine_steps = 0;
    {
      mfem::Vector r(B.Size()), dx(B.Size());
      const double nb = std::sqrt(std::max(allsum(B * B), 1e-300));
      double prev = 1e300;
      for (int step = 0; step < 4; ++step) {
        Kop->Mult(X, r);
        r -= B;
        r *= -1.0;  // r = B - K X
        const double rel = std::sqrt(allsum(r * r)) / nb;
        if (rel < 1e-17 || rel > 0.5 * prev) break;  // at the floor, or no longer improving
        prev = rel;
        dx = 0.0;
        pcg.Mult(r, dx);
        X += dx;
        ++refine_steps;
      }
    }
    mfem::Vector port_residual(B.Size());
    Kop->Mult(X, port_residual);
    port_residual -= B;
    const double port_rel = std::sqrt(allsum(port_residual * port_residual) /
                                      std::max(allsum(B * B), 1e-300));
    log(2, strcat("  port conduction solve: ", port_its, " PCG iterations, ", refine_steps,
                  " refinement steps, relative residual ", port_rel));
    if (!(std::isfinite(port_rel) && port_rel < 1e-8)) {  // port_rel is global: every rank takes this branch
      throw Error(strcat("port conduction solve failed its true-residual check (relative residual ", port_rel,
                         " after ", port_its, " PCG iterations and ", refine_steps,
                         " refinement steps; the gate is 1e-8)"),
                  path, worst_elements_note(P, "").substr(1));
    }
    k.RecoverFEMSolution(X, zb, V);
    // raw current with sigma = 1: I = int |grad V|^2 dV (unit voltage), and per piece
    double Iraw = 0;
    std::vector<double> Ik(pt.pieces, 0.0);
    mfem::Vector gV(3);
    for (int e = 0; e < ne; ++e) {
      if (pm.GetAttribute(e) != pattr) continue;
      AXMP_REQUIRE(pm.GetElementBaseGeometry(e) == mfem::Geometry::TETRAHEDRON,
                  "a port region must be meshed with tetrahedra (its feed integrals share one tetrahedron rule)", "/pickup");
      mfem::ElementTransformation* T = pm.GetElementTransformation(e);
      const auto& ir = port_feed_rule(P.order);
      double Ie = 0;
      for (int q = 0; q < ir.GetNPoints(); ++q) {
        T->SetIntPoint(&ir.IntPoint(q));
        V.GetGradient(*T, gV);
        Ie += (gV * gV) * ir.IntPoint(q).weight * T->Weight();
      }
      Iraw += Ie;
      Ik[pt.piece_of.at(P.loc2ser[e])] += Ie;
    }
    Iraw = allsum(Iraw);
    AXMP_REQUIRE(Iraw > 0, "the port conduction problem carries no current", path);
    std::vector<std::string> piece_warn;
    const json pieces_json = port_pieces_json(pt, Ik, Iraw, region, piece_warn);
    for (const auto& w : piece_warn) warnings.push_back(w);
    const double scale = -P.I_pick / Iraw;  // J = -sigma grad V, normalized to I_pick
    if (primary) { P.port_scale = scale; P.port_attr = pattr; }
    else { extra->scale = scale; extra->attr = pattr; }
    const json terminal_ids=diagnostics["terminal_body_ids"];
    diagnostics = {{"terminal_body_ids",terminal_ids},{"region", region}, {"terminal_patches", npatch}, {"port_pieces", pt.pieces},
                   {"conduction_relative_residual", port_rel}, {"conduction_refinement_steps", refine_steps},
                   {"raw_conductance_m", Iraw},
                   {"normalization_current_A", P.I_pick}, {"toward", {toward.x,toward.y,toward.z}}};
    if (pt.pieces > 1) diagnostics["pieces"] = pieces_json;
    SourceJ Jp;
    mfem::ParGridFunction* Vp = &V;
    Jp.by_attr[pattr] = [Vp, scale](const mfem::Vector&, mfem::ElementTransformation& T, mfem::Vector& out) {
      mfem::Vector g(3);
      Vp->GetGradient(T, g);
      out(0) = scale * g(0);
      out(1) = scale * g(1);
      out(2) = scale * g(2);
    };
    mfem::ParLinearForm bl(&fes);
    bl.AddDomainIntegrator(new mfem::VectorFEDomainLFIntegrator(Jp, &port_feed_rule(P.order)));
    bl.Assemble();
    bl.ParallelAssemble(source);
    };
    if (!d.pickup) return;  // modes-only RF design (3D cavity): no readout port
    if (!d.pickup->port_boundary.empty()) {
      prepare_surface_port(P, d, warnings);
      return;
    }
    prepare_port(d.pickup->port, d.pickup->toward, nullptr, b);
    P.extra_ports.clear();
    P.extra_ports.reserve(d.fullwave.ports.size());
    for (const auto& port : d.fullwave.ports) {
      P.extra_ports.emplace_back();
      auto& extra = P.extra_ports.back();
      extra.name = port.name;
      extra.region = port.region;
      mfem::Vector unused_source(fes.GetTrueVSize());
      spec::Vec3 direction = port.toward;
      prepare_port(port.region, direction, &extra, unused_source);
    }

}

namespace {
// A design with a background field and a nonlinear magnetic law (a region of kind "soft_magnetic"): its stored energy
// is not defined (static.energy_undefined). Decided from the document alone, before anything is meshed.
bool background_with_law_3d(const spec::Design& d) {
  if (d.background.type.empty()) return false;
  for (const auto& g : d.regions) {
    auto it = d.materials.find(g.material);
    if (it != d.materials.end() && it->second.kind == spec::MaterialKind::Iron) return true;
  }
  return false;
}
}  // namespace

namespace {

// The plug-in laws of a 3D solve: every MPI rank loads its own copy, and the verdict is reduced before any rank goes on:
// the error of the lowest rank that failed (its code, where, hint and details) is raised on every rank, so that a library
// missing on one node, or a create that fails on one rank, refuses on all of them and leaves none waiting.
void prepare_plugins_on_every_rank(spec::Design& d, bool allow) {
  if (!plugin_laws::any(d)) return;
  ensure_mpi();
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  std::string mine;
  try {
    plugin_laws::prepare(d, allow);
  } catch (const Error& e) {
    mine = json{{"what", e.message()}, {"where", e.where()}, {"hint", e.hint()}, {"code", e.code()}, {"details", e.details()}}.dump();
  } catch (const std::exception& e) {
    mine = json{{"what", e.what()}, {"where", ""}, {"hint", ""}, {"code", ""}, {"details", ""}}.dump();
  }
  const int none = std::numeric_limits<int>::max();
  int failed = mine.empty() ? none : rank, lowest = none;
  MPI_Allreduce(&failed, &lowest, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (lowest == none) return;
  long n = rank == lowest ? static_cast<long>(mine.size()) : 0;
  MPI_Bcast(&n, 1, MPI_LONG, lowest, MPI_COMM_WORLD);
  std::string text = rank == lowest ? mine : std::string(static_cast<size_t>(n), '\0');
  MPI_Bcast(text.data(), static_cast<int>(n), MPI_CHAR, lowest, MPI_COMM_WORLD);
  const json j = json::parse(text);
  throw Error(j.at("what").get<std::string>(), j.at("where").get<std::string>(), j.at("hint").get<std::string>(),
              j.at("code").get<std::string>(), j.at("details").get<std::string>());
}

}  // namespace

void Model3D::run(const SolveOptions& o) {
  // the design's magnetic-law plug-ins: refused, or loaded and checked on every rank, before anything is meshed
  if (!o.mesh_only) prepare_plugins_on_every_rank(d_, o.allow_plugins);
  run_solves(o);
  if (o.mesh_only) return;
  const json plugins = plugin_laws::results(d_);
  if (!plugins.is_null()) results_["plugins"] = plugins;
}

void Model3D::run_solves(const SolveOptions& o) {
  const auto& ad = d_.mesh.adapt;
  if (o.mesh_only) {  // `axmp mesh`: generate the mesh files and stop
    run_once(o);
    return;
  }
  // a solver failure's mesh check (worst_elements_note) may come after results.mesh was written
  auto publish_mesh_check = [this]() {
    if (p_ && p_->mesh_info.contains("worst_elements") && results_.contains("mesh"))
      results_["mesh"]["info"]["worst_elements"] = p_->mesh_info["worst_elements"];
  };
  // a static nonlinear solve that did not converge: results written and marked on every rank (newton_marks.hpp), from
  // a flag reduced over the ranks, so that `axmp solve` exits with status 3 on every rank
  auto mark = [this]() {
    if (!p_) return;
    std::string reason = p_->newton_reason;
    int flag = reason.empty() ? 0 : 1, any = flag;
    MPI_Allreduce(&flag, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (any && reason.empty()) reason = "not_converged_on_another_rank";
    // law_out_of_range is decided from counts reduced over the ranks: the same reason and text on every rank
    const bool law_out = reason == "law_out_of_range";
    if (any) newton::mark_not_converged(results_, reason, law_out ? "law_out_of_range" : "not_converged", law_out ? p_->law_lead : "");
  };
  if (ad.cycles <= 0) {
    run_once(o);
    if (d_.fullwave.enabled) fullwave_analysis(o);
    publish_mesh_check();
    mark();
    return;
  }
  // The stored energy of a design with a background field and a nonlinear law is not defined (as in 2D): a watch list
  // that names W_mag is refused before anything is solved, and the default list watches the reaction's secant form in
  // its place (with a finding).
  const bool energy_undefined = background_with_law_3d(d_);
  if (energy_undefined && ad.watch_given && std::find(ad.watch.begin(), ad.watch.end(), "W_mag") != ad.watch.end())
    throw Error("mesh.adapt.watch names W_mag, but the stored magnetic energy of a design with a background field and "
                "a nonlinear magnetic law is not defined",
                "/mesh/adapt/watch",
                "Watch Psi, L_p or Gamma (the pickup's surface-loss factors) instead, or leave the watch list out (it "
                "then watches Psi, L_p and the reaction's secant form, static.reaction_secant_form_J).",
                model::codes::static_energy_undefined);
  std::vector<std::string> watch = ad.watch;
  const bool replaced = energy_undefined && !ad.watch_given &&
                        std::find(watch.begin(), watch.end(), "W_mag") != watch.end();
  if (replaced) std::replace(watch.begin(), watch.end(), std::string("W_mag"), std::string("reaction_secant_form"));
  std::string nothing;  // why the watched quantities cannot converge (none is nonzero), when that is so
  // adaptive refinement (as in 2D): re-mesh with target sizes from the indicators until Psi, L_p, W settle
  SolveOptions oc = o;
  json hist = json::array();
  bool converged = false;
  std::string why;
  for (int cyc = 0;; ++cyc) {
    if (cyc > 0) p_ = std::make_unique<Impl>();
    run_once(oc);
    const std::vector<double> eta2 = error_indicators();
    double tot = 0;
    for (double x : eta2) tot += x;
    json row = adapt_row(cyc, results_["mesh"]["elements"].get<long>(), results_["mesh"]["dofs"].get<long>(), results_,
                         std::sqrt(tot));
    // the 3D engine reports the reaction's secant form under static (adapt_row reads the axisymmetric engine's place)
    const json st = results_.value("static", json::object());
    if (st.contains("reaction_secant_form_J")) row["reaction_secant_form_J"] = st["reaction_secant_form_J"];
    if (!hist.empty()) {
      // a design whose stored energy is not defined learns when nothing it watches can converge; every other design
      // keeps the stopping test it had
      const double change = adapt_change(hist.back(), row, watch, energy_undefined ? &nothing : nullptr);
      row["max_relative_change"] = change;
      if (change < ad.tol) converged = true;
    }
    hist.push_back(row);
    if (p_->rank == 0)
      log(1, strcat("adaptive cycle ", cyc, ": ", row["elements"].dump(), " elements, estimated error ", std::sqrt(tot)));
    if (converged) break;
    if (!nothing.empty()) {  // refining further cannot settle quantities that are all zero
      why = "adaptive refinement stopped: " + nothing;
      break;
    }
    if (cyc >= ad.cycles) {
      why = "adaptive refinement stopped after " + std::to_string(ad.cycles) + " cycles before the quantities settled";
      break;
    }
    const Impl& P = *p_;
    mfem::ParMesh& vm = P.vmesh();
    const int ne = vm.GetNE(), pord = P.order;
    const double eta_t2 = ad.reduction * ad.reduction * tot / std::max(ne, 1);
    std::vector<double> hnew(ne);
    double projected = 0;
    for (int e = 0; e < ne; ++e) {
      const double h = std::cbrt(6.0 * std::sqrt(2.0) * vm.GetElementVolume(e));  // regular-tetrahedron edge
      double f = eta2[e] > 0 ? std::pow(eta_t2 / eta2[e], 0.5 / (pord + 1.5)) : 1.0;  // eta_e ~ h^(p + 3/2)
      f = std::clamp(f, 0.3, 1.0);
      hnew[e] = h * f;
      projected += 1.0 / (f * f * f);
    }
    if (projected > ad.max_elements) {
      const double g = std::cbrt(projected / ad.max_elements);
      for (double& h : hnew) h *= g;
      why = "adaptive refinement limited by mesh.adapt.max_elements";
    }
    std::vector<double> hv(vm.GetNV(), 1e300);
    mfem::Array<int> vv;
    for (int e = 0; e < ne; ++e) {
      vm.GetElementVertices(e, vv);
      for (int v : vv) hv[v] = std::min(hv[v], hnew[e]);
    }
    const std::string path = oc.workdir + "/adapt_size_" + std::to_string(cyc) + ".bin";
    if (P.rank == 0) {
      std::ofstream f(path, std::ios::binary);
      const int32_t nn = 4;
      const int64_t cnt = ne;
      f.write(reinterpret_cast<const char*>(&nn), sizeof nn);
      f.write(reinterpret_cast<const char*>(&cnt), sizeof cnt);
      for (int e = 0; e < ne; ++e) {
        vm.GetElementVertices(e, vv);
        double rec[16];
        for (int k = 0; k < 4; ++k) {
          const double* x = vm.GetVertex(vv[k]);
          for (int i = 0; i < 3; ++i) rec[3 * k + i] = x[i];
          rec[12 + k] = hv[vv[k]];
        }
        f.write(reinterpret_cast<const char*>(rec), sizeof rec);
      }
    }
    oc.size_field_file = path;
  }
  results_["adapt"] = {{"converged", converged}, {"tolerance", ad.tol}, {"watch", watch}, {"history", hist}};
  if (!nothing.empty()) results_["adapt"]["reason"] = nothing;
  if (!converged && !why.empty()) results_["warnings"].push_back(why);
  if (replaced) {
    spec::EmFinding f;
    f.kind = spec::EmFinding::Kind::warning;
    f.error = Error("adaptive refinement watches the reaction's secant form (static.reaction_secant_form_J) in place "
                    "of W_mag: the stored magnetic energy of a design with a background field and a nonlinear magnetic "
                    "law is not defined",
                    "/mesh/adapt/watch",
                    "List the quantities to watch in mesh.adapt.watch (Psi, L_p, Gamma) to choose them; W_mag cannot "
                    "be watched for this design.",
                    model::codes::static_energy_undefined);
    results_["warnings"].push_back(f.error.code() + ": " + f.error.message());
    if (!results_.contains("findings") || !results_["findings"].is_array()) results_["findings"] = json::array();
    results_["findings"].push_back(spec::finding_json(f));
  }
  if (d_.fullwave.enabled) fullwave_analysis(o);
  publish_mesh_check();
  mark();
}

std::vector<double> Model3D::error_indicators() const {
  const Impl& P = *p_;
  mfem::ParMesh& vm = P.vmesh();
  const int ne = vm.GetNE();
  const mfem::ParGridFunction* fields[2] = {P.vA_lab(), P.have_pick ? P.vA_pick() : nullptr};
  std::vector<double> eta2(ne, 0.0);
  const mfem::IntegrationRule* verts = mfem::Geometries.GetVertices(mfem::Geometry::TETRAHEDRON);
  const mfem::IntegrationRule& ir = mfem::IntRules.Get(mfem::Geometry::TETRAHEDRON, 2 * P.order + 1);
  mfem::Array<int> vv;
  mfem::Vector B(3);
  auto shell = [&](int e) { return P.sh_attr > 0 && vm.GetAttribute(e) == P.sh_attr; };
  for (const mfem::ParGridFunction* g : fields) {
    if (!g) continue;
    // recovered vertex values per (vertex, attribute): material interfaces keep their jumps
    std::map<std::pair<int, int>, std::array<double, 4>> rec;
    for (int e = 0; e < ne; ++e) {
      if (shell(e)) continue;
      vm.GetElementVertices(e, vv);
      mfem::ElementTransformation* T = vm.GetElementTransformation(e);
      for (int k = 0; k < 4; ++k) {
        T->SetIntPoint(&verts->IntPoint(k));
        g->GetCurl(*T, B);
        auto& r = rec[{vv[k], vm.GetAttribute(e)}];
        for (int i = 0; i < 3; ++i) r[i] += B(i);
        r[3] += 1;
      }
    }
    std::vector<double> el(ne, 0.0);
    double norm = 0;
    for (int e = 0; e < ne; ++e) {
      if (shell(e)) continue;
      vm.GetElementVertices(e, vv);
      std::array<double, 4> rv[4];
      for (int k = 0; k < 4; ++k) rv[k] = rec[{vv[k], vm.GetAttribute(e)}];
      mfem::ElementTransformation* T = vm.GetElementTransformation(e);
      for (int q = 0; q < ir.GetNPoints(); ++q) {
        const mfem::IntegrationPoint& ip = ir.IntPoint(q);
        T->SetIntPoint(&ip);
        g->GetCurl(*T, B);
        const double lam[4] = {1 - ip.x - ip.y - ip.z, ip.x, ip.y, ip.z}, w = ip.weight * T->Weight();
        for (int i = 0; i < 3; ++i) {
          double star = 0;
          for (int k = 0; k < 4; ++k) star += lam[k] * rv[k][i] / std::max(rv[k][3], 1.0);
          el[e] += (B(i) - star) * (B(i) - star) * w;
          norm += B(i) * B(i) * w;
        }
      }
    }
    if (norm > 0)
      for (int e = 0; e < ne; ++e) eta2[e] += el[e] / norm;
    // With Gamma watched (mesh.adapt.watch), the same recovery error of the pickup field on the conductor faces of
    // pickup.losses, weighted by 1/mu_r^2 of the field side (|H|^2, as Gamma) and relative to the faces' weighted
    // norm: it refines where the loss factor's error sits on the surfaces, which the volume term weighs by volume
    // only. Assigned to the field-side element.
    const auto& watch = d_.mesh.adapt.watch;
    if (g != fields[1] || std::find(watch.begin(), watch.end(), "Gamma") == watch.end()) continue;
    // per attribute: conductor or superconductor (the faces of pickup.losses), and 1/mu_r^2 of a field side, so that
    // the term weighs |H|^2 as Gamma does (linear and iron at their mu_r)
    static const spec::Material vacuum = spec::builtin_materials().at("vacuum");
    std::map<int, std::pair<bool, double>> attr_info;
    for (int e = 0; e < ne; ++e) {
      const int a = vm.GetAttribute(e);
      if (attr_info.count(a)) continue;
      const spec::Region* reg = d_.find_region(P.region_of_attr.count(a) ? P.region_of_attr.at(a) : "air");
      const spec::Material& m = reg ? d_.materials.at(reg->material) : vacuum;
      const bool magnetic = m.kind == spec::MaterialKind::Linear || m.kind == spec::MaterialKind::Iron;
      attr_info[a] = {m.kind == spec::MaterialKind::Superconductor || m.kind == spec::MaterialKind::Conductor,
                      magnetic ? 1.0 / (m.mu_r * m.mu_r) : 1.0};
    }
    auto rfc = [&](int e) { return attr_info.at(vm.GetAttribute(e)).first; };
    const mfem::IntegrationRule& irs = mfem::IntRules.Get(mfem::Geometry::TRIANGLE, 2 * P.order + 2);
    std::vector<double> es(ne, 0.0);
    double snorm = 0;
    mfem::Vector nor(3);
    for (int f = 0; f < vm.GetNumFaces(); ++f) {
      int e1, e2;
      vm.GetFaceElements(f, &e1, &e2);
      if (e1 < 0 || e2 < 0 || rfc(e1) == rfc(e2)) continue;
      const int ev = rfc(e1) ? e2 : e1;
      if (shell(ev)) continue;
      vm.GetElementVertices(ev, vv);
      std::array<double, 4> rv[4];
      for (int k = 0; k < 4; ++k) rv[k] = rec[{vv[k], vm.GetAttribute(ev)}];
      mfem::FaceElementTransformations* FT = vm.GetFaceElementTransformations(f);
      for (int q = 0; q < irs.GetNPoints(); ++q) {
        const mfem::IntegrationPoint& ip = irs.IntPoint(q);
        FT->SetAllIntPoints(&ip);
        mfem::ElementTransformation& T = ev == e1 ? *FT->Elem1 : *FT->Elem2;
        g->GetCurl(T, B);
        mfem::CalcOrtho(FT->Jacobian(), nor);
        const mfem::IntegrationPoint& ep = T.GetIntPoint();
        const double lam[4] = {1 - ep.x - ep.y - ep.z, ep.x, ep.y, ep.z};
        const double w = ip.weight * nor.Norml2() * attr_info.at(vm.GetAttribute(ev)).second;
        for (int i = 0; i < 3; ++i) {
          double star = 0;
          for (int k = 0; k < 4; ++k) star += lam[k] * rv[k][i] / std::max(rv[k][3], 1.0);
          es[ev] += (B(i) - star) * (B(i) - star) * w;
          snorm += B(i) * B(i) * w;
        }
      }
    }
    if (snorm > 0)
      for (int e = 0; e < ne; ++e) eta2[e] += es[e] / snorm;
  }
  return eta2;
}

void Model3D::run_once(const SolveOptions& o) {
  Timer timer;
  json timing;
  double t_last = 0;
  auto lap = [&](const char* stage) {
    double t = timer.seconds();
    timing[stage] = t - t_last;
    t_last = t;
  };
  ensure_mpi();
  check_integer_solver_env();  // a bad AXMP_AMS_* or AXMP_FW_AMS_* stops the run here, before meshing
  (void)newton::test_fault();  // likewise the static Newton solves' test hook
  Impl& P = *p_;
  P.newton_reason.clear();
  P.law_lead.clear();
  P.bg_scale = 1.0;  // a previous run's non-converged state may have left its drive factor
  auto& d = d_;
  json warnings = json::array();
  MPI_Comm_size(MPI_COMM_WORLD, &P.nranks);
  MPI_Comm_rank(MPI_COMM_WORLD, &P.rank);
  const int saved_log = log_level();
  if (P.rank != 0) log_level() = 0;
  struct LogRestore {
    int v;
    ~LogRestore() { log_level() = v; }
  } log_restore{saved_log};

  // ------------------------------------------------------------ mesh
  {
    json in = mesher_input_3d(d, o, &P.attr_of_region, &P.region_of_attr);
    std::error_code ec;
    std::filesystem::create_directories(o.workdir, ec);
    const std::string base = o.workdir + "/mesh3d";
    if (P.rank == 0) std::ofstream(base + "_in.json") << in.dump(2);
    std::string mesher = axi::find_mesher(o.mesher);
    log(1, "meshing (3D)");
    int rc = 0;
    if (P.rank == 0 && d.mesh.file.empty()) rc = run_mesher(mesher, base + "_in.json", base + "_mesher.log");
    MPI_Bcast(&rc, 1, MPI_INT, 0, MPI_COMM_WORLD);
    json info;
    std::ifstream f(d.mesh.file.empty()?base + "_info.json":d.mesh.info_file);
    if (f) info = json::parse(f, nullptr, false);
    if (rc != 0 || !info.is_object() || !info.value("ok", false)) {
      std::string why = info.is_object() ? info.value("error", std::string("unknown")) : "no info file";
      throw Error("3D mesh generation failed: " + why, "/regions", "See " + base + "_mesher.log.");
    }
    P.mesh_info = info;
    log(1, strcat("mesh: ", info.value("elements_3d", 0), " tetrahedra in ", info.value("seconds", 0.0), " s"));
    if (d.mesh.file.empty())
      for (const auto& w : mesher_warnings(base + "_mesher.log")) warnings.push_back(w);
    const std::string mesh_path=d.mesh.file.empty()?base+".msh":d.mesh.file;
    if (o.mesh_only) {
      // the curved-element check the solve would apply, reported without solving (no straightening here)
      mfem::Mesh sm(mesh_path.c_str(), 1, 1, true);
      if (sm.GetNodes()) {
        std::size_t n = 0;
        for (int e = 0; e < sm.GetNE(); ++e)
          if (curved_element_invalid(sm, e)) ++n;
        P.mesh_info["curved_elements_invalid"] = n;
      }
      results_ = {{"mesh", {{"file", mesh_path}, {"info", P.mesh_info}}}, {"warnings", warnings}};
      spec::write_findings(results_, d.findings);
      return;
    }
    P.serial = std::make_unique<mfem::Mesh>(mesh_path.c_str(), 1, 1, true);
    if(!d.mesh.file.empty()) {
      P.mesh_info["imported_mesh_file"]=d.mesh.file;
      // every element of an imported mesh must carry the attribute of a design region (2 + region index), or 1 (air)
      std::set<int> unknown;
      for (int e = 0; e < P.serial->GetNE(); ++e) {
        const int a = P.serial->GetAttribute(e);
        if (a != axi::kAirAttr && !P.region_of_attr.count(a)) unknown.insert(a);
      }
      AXMP_REQUIRE(unknown.empty(), strcat("imported mesh ", d.mesh.file, " has elements with attribute ", *unknown.begin(),
                                          ", which is no design region"), "/mesh/file",
                  "Region k of the design (0-based, disabled regions skipped) owns attribute 2 + k; attribute 1 is air.");
      // the info file may name the volume groups: they must be the design's regions in the same order
      for (const auto& g : P.mesh_info.value("groups", json::array())) {
        if (g.value("dim", 0) != 3 || !g.contains("name") || !g.contains("attr")) continue;
        const int a = g.at("attr").get<int>();
        const std::string nm = g.at("name").get<std::string>();
        auto it = P.region_of_attr.find(a);
        AXMP_REQUIRE(it != P.region_of_attr.end() && it->second == nm,
                    strcat("imported mesh attribute ", a, " is '", nm, "' in ", d.mesh.info_file, " but the design gives it to '",
                           it == P.region_of_attr.end() ? std::string("(no region)") : it->second, "'"), "/regions",
                    "Keep the regions of an imported design in the order written by the importer (attribute 2 + k).");
      }
    }
    // curved (second-order) elements can be inverted near thin curved features: check det J at
    // quadrature points and fall back to straight-sided geometry if any element is invalid
    if (P.serial->GetNodes()) {
      mfem::Mesh& sm = *P.serial;
      auto invalid = [&](int e) { return curved_element_invalid(sm, e); };
      std::vector<int> bad;
      for (int e = 0; e < sm.GetNE(); ++e)
        if (invalid(e)) bad.push_back(e);
      P.mesh_info["curved_elements_invalid"] = bad.size();
      if (!bad.empty()) {
        // straighten only the offending elements: their high-order nodes move to the linear positions
        mfem::GridFunction& nodes = *sm.GetNodes();
        const mfem::FiniteElementSpace* nfes = nodes.FESpace();
        int fixed_pass = 0;
        for (int pass = 0; pass < 3 && !bad.empty(); ++pass) {
          for (int e : bad) {
            mfem::Array<int> vd, vv;
            nfes->GetElementVDofs(e, vd);
            sm.GetElementVertices(e, vv);
            const mfem::IntegrationRule& nir = nfes->GetFE(e)->GetNodes();
            const int nd = nir.GetNPoints();
            for (int i = 0; i < nd; ++i) {
              const mfem::IntegrationPoint& ip = nir.IntPoint(i);
              const double l[4] = {1 - ip.x - ip.y - ip.z, ip.x, ip.y, ip.z};
              for (int c = 0; c < 3; ++c) {
                double x = 0;
                for (int k = 0; k < 4; ++k) x += l[k] * sm.GetVertex(vv[k])[c];
                const int dof = vd[c * nd + i];
                nodes(dof >= 0 ? dof : -1 - dof) = x;
              }
            }
          }
          std::vector<int> still;
          for (int e = 0; e < sm.GetNE(); ++e)
            if (invalid(e)) still.push_back(e);
          bad.swap(still);
          fixed_pass = pass + 1;
        }
        if (!bad.empty()) {
          warnings.push_back(strcat(bad.size(), " curved elements stay invalid; using straight-sided geometry"));
          sm.SetCurvature(1, false, 3, mfem::Ordering::byVDIM);
        } else {
          log(1, strcat("mesh: straightened ", P.mesh_info["curved_elements_invalid"].get<size_t>(),
                        " inverted curved elements locally (", fixed_pass, " pass(es))"));
          warnings.push_back(strcat(P.mesh_info["curved_elements_invalid"].get<size_t>(),
                                    " inverted curved elements were straightened locally (geometry approximated there)"));
        }
      }
    }
    for (int i = 0; i < d.mesh.refinements; ++i) P.serial->UniformRefinement();
    // Check the identical serial mesh on every rank before partitioning/collectives.
    // Affine slivers have constant det(J), so the curved-geometry test cannot detect them.
    double worst_aspect = 0; int worst_element = -1;
    for (int e = 0; e < P.serial->GetNE(); ++e) {
      const double h = P.serial->GetElementSize(e, 1);
      const double hv = P.serial->GetElementSize(e, 2);
      const int attr = P.serial->GetAttribute(e);
      AXMP_REQUIRE(detail::valid_element_width(h, hv),
                  strcat("degenerate 3D mesh element ", e, " in region ", P.region_of_attr[attr],
                         " (attribute ", attr, "): minimum width ", h, ", maximum width ", hv),
                  "/mesh", "Jacobian aspect ratio must be <= 1e6. Remesh with different size/surface_size or repair near-zero-volume CAD fragments.");
      if (hv/h > worst_aspect) { worst_aspect=hv/h; worst_element=e; }
    }
    P.mesh_info["maximum_jacobian_aspect_ratio"] = worst_aspect;
    P.mesh_info["worst_aspect_element"] = worst_element;
    if (worst_aspect > 1e3)
      warnings.push_back(strcat("3D mesh Jacobian aspect ratio ", worst_aspect, " at element ", worst_element,
                               " exceeds 1e3: inspect thin features and verify residuals and mesh convergence"));
    // partition (METIS); local elements keep the serial order within each rank
    const int nser = P.serial->GetNE();
    P.ser_attr.resize(nser);
    for (int s2 = 0; s2 < nser; ++s2) P.ser_attr[s2] = P.serial->GetAttribute(s2);
    P.loc2ser.clear();
    if (P.nranks > 1) {
      int* part = nullptr;
      {  // METIS swaps process-wide signal handlers: under the lock every METIS call takes (sym_solver.hpp)
        std::lock_guard<std::mutex> metis(axmp::metis_mutex());
        part = P.serial->GeneratePartitioning(P.nranks, 1);
      }
      for (int s2 = 0; s2 < nser; ++s2)
        if (part[s2] == P.rank) P.loc2ser.push_back(s2);
      P.pmesh = std::make_unique<mfem::ParMesh>(MPI_COMM_WORLD, *P.serial, part);
      delete[] part;
    } else {
      P.loc2ser.resize(nser);
      std::iota(P.loc2ser.begin(), P.loc2ser.end(), 0);
      P.pmesh = std::make_unique<mfem::ParMesh>(MPI_COMM_WORLD, *P.serial);
    }
    AXMP_REQUIRE(static_cast<int>(P.loc2ser.size()) == P.pmesh->GetNE(), "internal: partition size mismatch");
    {  // the local/serial element correspondence: same element maps at the reference vertices (curved meshes
       // reset ParMesh vertices from the nodes, so compare the maps, with a tolerance)
      mfem::Vector mn, mx, xl(3), xs(3);
      P.serial->GetBoundingBox(mn, mx);
      double Lb = 0;
      for (int i = 0; i < 3; ++i) Lb = std::max(Lb, mx(i) - mn(i));
      for (int e = 0; e < P.pmesh->GetNE(); e += std::max(1, P.pmesh->GetNE() / 16)) {
        const mfem::IntegrationRule& rv = *mfem::Geometries.GetVertices(P.pmesh->GetElementBaseGeometry(e));
        mfem::ElementTransformation* Tl = P.pmesh->GetElementTransformation(e);
        mfem::ElementTransformation* Ts = P.serial->GetElementTransformation(P.loc2ser[e]);
        for (int k = 0; k < rv.GetNPoints(); ++k) {
          Tl->Transform(rv.IntPoint(k), xl);
          Ts->Transform(rv.IntPoint(k), xs);
          xl -= xs;
          AXMP_REQUIRE(xl.Normlinf() <= 1e-9 * Lb, "internal: partitioned element order differs from the serial mesh");
        }
      }
    }
    if (P.nranks > 1) log(1, strcat("3D mesh partitioned over ", P.nranks, " MPI ranks"));
  }
  lap("mesh_s");
  mfem::ParMesh& pm = *P.pmesh;
  const int ne = pm.GetNE();
  P.order = o.order > 0 ? o.order : d.mesh.order;
  if (P.order >= 3)
    warnings.push_back("3D order >= 3 is not validated: AMS-PCG can stall next to thin features and slits, and its gauge regularization costs 1e-7 of Psi instead of 1e-8; prefer order 2");
  for (auto& w : d.windings)
    if (!w.conductor.empty())
      warnings.push_back("winding '" + w.name + "' names a conductor ('" + w.conductor +
                         "'), but critical-current margins are computed by the axisymmetric engine only");
  P.fec = std::make_unique<mfem::ND_FECollection>(P.order, 3);
  P.fes = std::make_unique<mfem::ParFiniteElementSpace>(&pm, P.fec.get());
  P.fec1 = std::make_unique<mfem::ND_FECollection>(1, 3);
  P.fes1 = std::make_unique<mfem::ParFiniteElementSpace>(&pm, P.fec1.get());
  P.fes1s = std::make_unique<mfem::FiniteElementSpace>(P.serial.get(), P.fec1.get());
  mfem::ParFiniteElementSpace& fes = *P.fes;
  log(1, strcat("3D space: ND order ", P.order, ", ", fes.GlobalTrueVSize(), " DOFs"));

  // ------------------------------------------------------------ element data
  static const spec::Material vacuum = spec::builtin_materials().at("vacuum");
  P.elem_region.resize(ne);
  P.elem_mat.resize(ne);
  P.elem_law.assign(ne, nullptr);
  P.elem_bh.assign(ne, nullptr);
  // the law of each iron material, and its isotropic view (every law the engines take is isotropic)
  std::map<std::string, const MagneticLaw*> law_of_material;
  std::map<std::string, const BHLaw*> bh_of;
  for (auto& [name, m] : d.materials) {
    if (m.kind == spec::MaterialKind::Iron) {
      P.laws.push_back(make_law(m.bh));
      law_of_material[name] = P.laws.back().get();
      bh_of[name] = P.laws.back()->isotropic();
    }
  }
  P.bh_of_material = bh_of;
  for (int e = 0; e < ne; ++e) {
    int a = pm.GetAttribute(e);
    std::string reg = P.region_of_attr.count(a) ? P.region_of_attr[a] : "air";
    P.elem_region[e] = reg;
    const spec::Region* g = d.find_region(reg);
    P.elem_mat[e] = g ? &d.materials.at(g->material) : &vacuum;
    if (g && P.elem_mat[e]->kind == spec::MaterialKind::Iron) {
      P.elem_law[e] = law_of_material.at(g->material);
      P.elem_bh[e] = P.elem_law[e]->isotropic();
    }
  }
  // a material with an object-form B-H law in the design's regions: the small-signal models and the inductances apply
  // (decided on the document, so the same on every rank)
  bool object_laws = false;
  for (const spec::Region& g : d.regions)
    if (small_signal::object_law(d.materials.at(g.material))) object_laws = true;
  auto is_sc = [&](int e) { return P.elem_mat[e]->kind == spec::MaterialKind::Superconductor; };
  auto is_cond = [&](int e) { return P.elem_mat[e]->kind == spec::MaterialKind::Conductor; };
  // serial element materials (topology on the serial mesh)
  const int nser = P.serial->GetNE();
  std::vector<const spec::Material*> ser_mat(nser);
  std::vector<std::string> ser_region(nser);
  for (int s2 = 0; s2 < nser; ++s2) {
    const int a = P.ser_attr[s2];
    ser_region[s2] = P.region_of_attr.count(a) ? P.region_of_attr[a] : "air";
    const spec::Region* g = d.find_region(ser_region[s2]);
    ser_mat[s2] = g ? &d.materials.at(g->material) : &vacuum;
  }
  auto ser_sc = [&](int s2) { return ser_mat[s2]->kind == spec::MaterialKind::Superconductor; };
  auto ser_cond = [&](int s2) { return ser_mat[s2]->kind == spec::MaterialKind::Conductor; };
  std::vector<int> ser2loc(nser, -1);
  for (int e = 0; e < ne; ++e) ser2loc[P.loc2ser[e]] = e;
  const bool nonlinear = std::any_of(ser_mat.begin(), ser_mat.end(), [](auto* m) { return m->kind == spec::MaterialKind::Iron; });
  if (!d.background.type.empty()) {
    P.bg = std::make_unique<BackgroundField>(d.background);
    // with nonlinear iron the stored energy is not defined at all (the finding static.energy_undefined says so)
    if ((d.pickup || !d.windings.empty()) && !nonlinear)  // a design with neither (an eigenmode design) has no W_mag or cost
      warnings.push_back("a background field is present: W_mag and cost exclude the background magnet");
  }
  // A background and nonlinear iron: the law is evaluated at the total field B_tot = B_bg + curl u in every magnetic
  // element of the reduced (reaction) field u, which is solved by Newton with an Armijo line search; the stored energy
  // is not defined (static.energy_J null).
  const bool bgnl = P.bg && nonlinear;
  const Model3D::Impl* bgp = bgnl ? &P : nullptr;  // the background of the law in the coefficients

  if(d.fullwave.rf_only) {
    AXMP_REQUIRE(d.mesh.adapt.cycles==0,"rf_only does not run magnetostatic adaptation","/mesh/adapt");
    prepare_rf_ports(P,d,o,warnings);
    // Zero placeholders are never promoted to an MQS anchor or B0 solution.
    P.A_lab=std::make_unique<mfem::ParGridFunction>(&fes);*P.A_lab=0.0;
    P.A_pick=std::make_unique<mfem::ParGridFunction>(&fes);*P.A_pick=0.0;
    P.have_lab=true;P.have_pick=false;
    if(P.nranks>1) P.view_A_lab=P.gather(*P.A_lab);
    lap("rf_port_setup_s");timing["total_s"]=timer.seconds();
    results_={{"version",kVersion},{"design",{{"name",d.name},{"parameters",d.parameters},{"symmetry","3d"}}},
      {"warnings",warnings},{"static",{{"status","not computed; RF-only prescribed source"}}},
      {"coupling",{{"status","no MQS anchor computed"},{"device_radius_m",P.mesh_info.value("device_radius",0.0)}}},
      {"mesh",{{"elements",nser},{"order",P.order},{"mpi_ranks",P.nranks},{"dofs",fes.GlobalTrueVSize()},{"info",P.mesh_info}}},
      {"timing",timing},{"solver",{{"path","rf_only"},{"hypre_device",hypre_device_label()}}},
      {"benchmarks",json::array()}};
    spec::write_findings(results_, d.findings);
    return;
  }

  // reluctivity per attribute (linear)
  const int max_attr = pm.attributes.Max();
  mfem::Vector nu_attr(max_attr);
  nu_attr = 1.0 / mu0;
  for (int s2 = 0; s2 < nser; ++s2) {  // all attributes, also those absent on this rank
    const auto* m = ser_mat[s2];
    if (m->kind == spec::MaterialKind::Linear || m->kind == spec::MaterialKind::Iron)
      nu_attr(P.ser_attr[s2] - 1) = 1.0 / (mu0 * m->mu_r);
  }
  mfem::PWConstCoefficient nu(nu_attr);
  ShellMap shell;
  if (P.mesh_info.value("shell_attr", -1) > 0 && P.mesh_info.value("shell_outer_radius", 0.0) >
                                                     P.mesh_info.value("shell_inner_radius", 0.0)) {
    shell.attr = P.mesh_info["shell_attr"];
    shell.R1 = P.mesh_info["shell_inner_radius"];
    shell.R2 = P.mesh_info["shell_outer_radius"];
    const json c = P.mesh_info.value("domain_center", json::array({0, 0, 0}));
    for (int i = 0; i < 3; ++i) shell.c[i] = c[i].get<double>();
    P.sh_attr = shell.attr;
    P.sh_R1 = shell.R1;
    P.sh_R2 = shell.R2;
    for (int i = 0; i < 3; ++i) P.sh_c[i] = shell.c[i];
  }
  NuTensorCoefficient base_nu(nullptr, P.elem_bh, nu_attr, false, shell);  // linear, with the shell map
  auto in_shell = [&](int e) { return shell.attr > 0 && pm.GetAttribute(e) == shell.attr; };
  // background field added to B at the current integration point of T (physical elements only)
  auto add_bg = [&](mfem::ElementTransformation& T, mfem::Vector& Bv) {
    if (!P.bg || (shell.attr > 0 && T.Attribute == shell.attr)) return;
    mfem::Vector x(3);
    T.Transform(T.GetIntPoint(), x);
    double b[3];
    P.bg_at(x, b);
    for (int k = 0; k < 3; ++k) Bv(k) += b[k];
  };
  // ---- gauge regularization.  curl(nu curl .) is singular on gradients; a mass term eps |u|^2 makes the
  // system definite.  eps must be small against the *local* curl-curl scale nu_e/h_e^2, not against the
  // global one: with a single eps = 1e-8 nu0/L^2 (L the size of the whole mesh including the shell) the
  // gauge term is 1e-8 (h_e/L)^2 of the local stiffness, which next to a slit or a thin feature is at or
  // below round-off, so the gradient block is numerically singular there and AMS-PCG stalls.  Per element eps_e = kappa nu_e / h_e^2 makes the relative size of the gauge term exactly
  // kappa in every element.  Too small a kappa is lost in the round-off of the curl-curl entries, AMS's
  // gradient-space (beta) matrix becomes numerically singular and the solve breaks down loudly; too large
  // a kappa biases the solution (the bias is linear in kappa: 6e-8 of Psi at kappa = 1e-12).
  const SolverOpts so;
  // kappa of the gauge mass. Its lower bound is where the term disappears into the round-off of the
  // curl-curl entries, and that floor grows with the conditioning of the element matrices, hence with the
  // order: the toroid-with-slit case stalls below 1e-13 at ND2 and below 1e-11 at ND3, so kappa is
  // calibrated per order (docs/validation/ams_robustness.md).
  const double kappa = so.gauge >= 0 ? so.gauge : (P.order >= 3 ? 1e-11 : 1e-12);
  double L = 0;
  {
    mfem::Vector mn, mx;
    P.serial->GetBoundingBox(mn, mx);
    for (int i = 0; i < 3; ++i) L = std::max(L, mx(i) - mn(i));
  }
  // nu_e / h_e^2 per element (h_e: smallest element width; in the shell the mean of the mapped tensor)
  std::vector<double> gauge_unit(ne), elem_h(ne);
  {
    mfem::DenseMatrix K;
    for (int e = 0; e < ne; ++e) {
      elem_h[e] = pm.GetElementSize(e, so.h_vol ? 0 : 1);
      double nue = nu_attr(pm.GetAttribute(e) - 1);
      if (P.elem_bh[e]) nue = 1.0 / mu0;  // iron: nu(|B|) rises towards nu0 as it saturates; use the largest
      if (in_shell(e)) {  // the mapped tensor varies within the element (and vanishes tangentially at R2)
        mfem::ElementTransformation* T = pm.GetElementTransformation(e);
        const auto& ir = mfem::IntRules.Get(pm.GetElementBaseGeometry(e), 2);
        double s = 0;
        for (int q = 0; q < ir.GetNPoints(); ++q) {
          T->SetIntPoint(&ir.IntPoint(q));
          shell.tensor(*T, ir.IntPoint(q), nue, K);
          s += K.Trace() / 3.0;
        }
        nue = s / ir.GetNPoints();
      }
      gauge_unit[e] = nue / (elem_h[e] * elem_h[e]);
    }
  }
  std::vector<double> eps_e(ne);
  for (int e = 0; e < ne; ++e)
    eps_e[e] = so.global_gauge ? kappa / (mu0 * L * L) : kappa * gauge_unit[e];
  ElemCoefficient eps(eps_e);

  // ------------------------------------------------------------ the background against the magnetic regions
  // Findings of this solve, written after the design's own (results.findings); collected apart from the design, so
  // that a re-solve (an adaptive cycle) does not list them twice. For a design with a background and nonlinear iron
  // each is also a warning "<code>: <message>"; a finding that a design without nonlinear iron can gain (a linear
  // region crossing a grid's edge, a bilinear grid) goes to `findings` only.
  spec::Design run_sink;  // its findings only
  auto add_finding = [&](spec::EmFinding f) {
    if (bgnl) warnings.push_back(f.error.code() + ": " + f.error.message());
    spec::append_finding(run_sink, std::move(f));
  };
  auto warning_finding = [](Error e) {
    spec::EmFinding f;
    f.kind = spec::EmFinding::Kind::warning;
    f.error = std::move(e);
    return f;
  };
  // the magnetic regions (iron, or linear with mu_r != 1), in the design's order; mag_of[e]: the index of element e's
  struct MagRegion {
    std::string name;
    bool law;
  };
  std::vector<MagRegion> mag_regions;
  std::vector<int> mag_of(ne, -1);
  {
    std::map<std::string, int> index;
    for (const spec::Region& g : d.regions) {
      if (!P.attr_of_region.count(g.name) || index.count(g.name)) continue;
      const spec::Material& m = d.materials.at(g.material);
      const bool law = m.kind == spec::MaterialKind::Iron;
      if (!law && !(m.kind == spec::MaterialKind::Linear && m.mu_r != 1.0)) continue;
      index[g.name] = static_cast<int>(mag_regions.size());
      mag_regions.push_back({g.name, law});
    }
    for (int e = 0; e < ne; ++e) {
      auto it = index.find(P.elem_region[e]);
      if (it != index.end() && !in_shell(e)) mag_of[e] = it->second;
    }
  }
  const bool grid_bg = P.bg && (P.bg->legacy() ? d.background.type == "grid" : P.bg->has_grid());
  const int nmag = static_cast<int>(mag_regions.size());
  auto region_list = [&](const json& regions) {
    std::string s;
    for (size_t i = 0; i < regions.size(); ++i)
      s += (i ? ", '" : "'") + regions[i]["region"].get<std::string>() + "'";
    return s;
  };
  if (grid_bg && nmag > 0 && d.background.interpolation == "bilinear") {
    // A bilinear grid interpolates B_r and B_z with kinks along its lines, which act as current sheets inside magnetic
    // material. The decision depends on the document only: the same on every rank.
    json nl = json::array(), lin = json::array();
    for (const MagRegion& m : mag_regions) (m.law ? nl : lin).push_back({{"region", m.name}});
    if (!nl.empty())
      throw Error("the bilinear background grid is not curl-free, so it acts as a current inside the nonlinear "
                  "magnetic region(s) " + region_list(nl),
                  "/background/interpolation",
                  "Use \"interpolation\": \"hermite\" (the default: a bicubic flux function, whose field has no kinks).",
                  model::codes::background_bilinear_grid, json{{"regions", nl}}.dump());
    add_finding(warning_finding(Error(
          "the bilinear background grid is not curl-free, so it acts as a current inside the magnetic region(s) " +
              region_list(lin),
          "/background/interpolation",
          "Use \"interpolation\": \"hermite\" (the default: a bicubic flux function, whose field has no kinks).",
          model::codes::background_bilinear_grid, json{{"regions", lin}}.dump())));
  }
  if (grid_bg && nmag > 0) {
    // Where the edge of the grid (the tabulated field drops to zero there) passes through magnetic material, the weak
    // form holds a current sheet nu_vac B_t inside the material. Decided on the material, per element (residual
    // quadrature points on both sides of the edge: BackgroundField::edge_distance < 0 inside, > 0 outside; the axis
    // side is not a cut) and per interior face shared by two magnetic elements of any regions lying on its two sides;
    // every region on the cut is named with the tangential background on the edge, and the design is refused when any
    // has a law. Magnetic material wholly outside the grid sees no background and is reported. On the serial mesh,
    // which every rank holds: the same decision on every rank.
    const mfem::IntegrationRule& irg = mfem::IntRules.Get(mfem::Geometry::TETRAHEDRON, 2 * P.order + 1);
    double r_lo = 0, r_hi = 0, z_lo = 0, z_hi = 0;
    P.bg->grid_box(r_lo, r_hi, z_lo, z_hi);
    std::map<std::string, int> mag_index;
    for (int k = 0; k < nmag; ++k) mag_index[mag_regions[k].name] = k;
    auto ser_mag = [&](int s2) {
      return !(shell.attr > 0 && P.ser_attr[s2] == shell.attr) && mag_index.count(ser_region[s2]) > 0;
    };
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> dmin(nser, inf), dmax(nser, -inf);
    {
      mfem::Vector xq(3);
      for (int s2 = 0; s2 < nser; ++s2) {
        if (!ser_mag(s2)) continue;
        mfem::ElementTransformation* T = P.serial->GetElementTransformation(s2);
        for (int q = 0; q < irg.GetNPoints(); ++q) {
          T->Transform(irg.IntPoint(q), xq);
          const double dd = P.bg->legacy() ? P.bg->edge_distance(std::hypot(xq(0), xq(1)), xq(2))
                                           : P.bg->edge_distance(xq.GetData());  // the grid term's cut, in its frame
          dmin[s2] = std::min(dmin[s2], dd);
          dmax[s2] = std::max(dmax[s2], dd);
        }
      }
    }
    std::vector<char> on_cut(nser, 0);
    for (int s2 = 0; s2 < nser; ++s2)  // straddles the edge
      if (ser_mag(s2) && dmin[s2] < 0 && dmax[s2] > 0) on_cut[s2] = 1;
    for (int f = 0; f < P.serial->GetNumFaces(); ++f) {  // a face between magnetic elements on the edge's two sides
      int e1 = -1, e2 = -1;
      P.serial->GetFaceElements(f, &e1, &e2);
      if (e1 < 0 || e2 < 0 || !ser_mag(e1) || !ser_mag(e2)) continue;
      auto across = [&](int a, int b) { return (dmax[a] <= 0 && dmin[b] > 0) || (dmax[a] < 0 && dmin[b] >= 0); };
      if (across(e1, e2) || across(e2, e1)) on_cut[e1] = on_cut[e2] = 1;
    }
    struct Acc {
      bool cut = false, outside = false, some_inside = false;
      double B_t = 0;
    };
    std::vector<Acc> acc(nmag);
    {
      mfem::Vector xq(3);
      for (int s2 = 0; s2 < nser; ++s2) {
        if (!ser_mag(s2)) continue;
        Acc& a = acc[mag_index.at(ser_region[s2])];
        if (dmin[s2] > 0 && !on_cut[s2]) a.outside = true;
        if (!(dmin[s2] > 0)) a.some_inside = true;
        if (!on_cut[s2]) continue;
        a.cut = true;
        mfem::ElementTransformation* T = P.serial->GetElementTransformation(s2);
        for (int q = 0; q < irg.GetNPoints(); ++q) {
          T->Transform(irg.IntPoint(q), xq);
          a.B_t = std::max(a.B_t, P.bg->legacy() ? tangential_at_edge(*P.bg, r_lo, r_hi, z_lo, z_hi,
                                                                      std::hypot(xq(0), xq(1)), xq(2))
                                                 : P.bg->tangential_at_edge(xq.GetData()));
        }
      }
    }
    json cuts = json::array();
    std::vector<std::string> cut_names, law_names, outside_names;
    std::vector<bool> outside_all;
    std::string sheet;
    for (int k = 0; k < nmag; ++k) {
      const Acc& a = acc[k];
      if (a.cut) {
        cuts.push_back({{"region", mag_regions[k].name}, {"tangential_B_T", a.B_t}, {"sheet_current_A_per_m", a.B_t / mu0}});
        cut_names.push_back(mag_regions[k].name);
        if (mag_regions[k].law) law_names.push_back(mag_regions[k].name);
        sheet += strcat(sheet.empty() ? " (" : ", ", a.B_t / mu0, " A/m in '", mag_regions[k].name, "'");
      } else if (a.outside) {
        outside_names.push_back(mag_regions[k].name);
        outside_all.push_back(!a.some_inside);
      }
    }
    if (!sheet.empty()) sheet += ": the tangential background on the edge over mu0)";
    const std::string hint = "Extend the grid's r and z ranges to cover the magnetic material, or move the material "
                             "inside the grid.";
    if (!law_names.empty())
      throw Error(strcat("the edge of the background grid passes through magnetic material of the region",
                         cut_names.size() > 1 ? "s " : " ", quoted_list(cut_names), ", where ", quoted_list(law_names),
                         law_names.size() > 1 ? " have" : " has",
                         " a nonlinear magnetic law: the background jumps to zero at the edge, which inside magnetic "
                         "material acts as a current sheet", sheet),
                  "/background", hint, model::codes::background_grid_edge, json{{"regions", cuts}}.dump());
    if (!cut_names.empty())
      add_finding(warning_finding(Error(
          strcat("the edge of the background grid passes through magnetic material of the region",
                 cut_names.size() > 1 ? "s " : " ", quoted_list(cut_names),
                 ": the background jumps to zero at the edge, which inside magnetic material acts as a current sheet",
                 sheet, ", and the field of the material includes it"),
          "/background", hint, model::codes::background_grid_edge, json{{"regions", cuts}}.dump())));
    // magnetic material wholly outside the grid sees no background at all (in `warnings` too with a law)
    if (!outside_names.empty()) {
      std::string which;
      for (size_t i = 0; i < outside_names.size(); ++i)
        which += strcat(i == 0 ? "" : (i + 1 == outside_names.size() ? " and " : ", "), "'", outside_names[i], "' (",
                        outside_all[i] ? "all of it" : "a part of it; the rest lies inside the grid", ")");
      add_finding(warning_finding(Error(
          strcat("magnetic material of the region", outside_names.size() > 1 ? "s " : " ", which,
                 " lies wholly outside the background grid, where the grid's field is zero: that material sees no "
                 "background"),
          "/background", "Extend the grid's r and z ranges to cover the magnetic material if the background reaches it.",
          model::codes::background_magnetic_region_outside_grid, json{{"regions", outside_names}}.dump())));
    }
  }
  if (bgnl)  // the stored energy of the reaction field in a background is not a defined quantity
    add_finding(warning_finding(Error(
        "the stored magnetic energy of a design with a background field and a nonlinear magnetic law is not defined: "
        "static.energy_J, coupling.W_mag_J, coupling.g_factor and the benchmarks' W_mag_at_req_J and cost are null",
        "/background",
        "static.reaction_secant_form_J reports the reaction field's secant quadratic form, (1/2) int nu(|B_bg + B|) |B|^2 "
        "dV with B the reaction field, which is not an energy; the potential of the interaction with the background, "
        "whose derivatives are the forces, is static.interaction_potential_J. Psi, L_p, the fields and the amplitude "
        "scaling are reported as for any design with nonlinear iron.",
        model::codes::static_energy_undefined)));
  // ------------------------------------------------------------ the general background kinds, before the solve
  // When the pickup flux is offered (decided by the document when it fixes the domain sphere, otherwise here on the
  // mesh's sphere; a legacy background whose axis misses the sphere's centre is checked here too), and the clearance
  // of analytic sources from the non-air elements. The same decision on every rank (serial mesh, document). A point
  // dipole inside the meshed domain is refused first, as validate does: no change of the pickup would help it.
  if (P.bg && !P.bg->legacy()) {  // a point dipole inside the meshed domain (the domain sphere of the mesh)
    const double Rdom = shell.attr > 0 ? shell.R1 : P.mesh_info.value("domain_radius", 0.0);
    const double c0[3] = {shell.c[0], shell.c[1], shell.c[2]};
    check_dipoles_outside(*P.bg, c0, Rdom);
  }
  if (P.bg && d.pickup && shell.attr > 0) {
    const bool decided = !P.bg->legacy() && d.mesh.file.empty() && d.mesh.domain_radius > 0 &&
                         shell.c[0] == 0 && shell.c[1] == 0 && shell.c[2] == 0 &&
                         std::fabs(shell.R1 - d.mesh.domain_radius) <= 1e-12 * shell.R1;
    if (!decided && (!P.bg->legacy() || std::hypot(shell.c[0], shell.c[1]) > 1e-9 * shell.R1)) {
      std::vector<Error> ws;
      check_psi_offered(d.background, *P.bg, shell.c, shell.R1, ws);
      for (Error& w : ws) add_finding(warning_finding(std::move(w)));
    }
  }
  json bg_source_resolution;  // h |grad B| / |B| per region near an analytic background source
  if (P.bg && !P.bg->legacy()) {
    if (P.bg->memory_bytes() > 0) log(1, strcat("background grid_A: ", P.bg->memory_bytes(), " bytes per rank"));
    // An analytic source (a loop's wire, a dipole) at least two element diameters from every non-air element (a
    // superconductor's interior elements: one diameter, a source that may run inside the body; it sees the background
    // through its surface only); the warning background.source_near_material where h |grad B| / |B| of the background
    // on a non-air element (a superconductor's surface elements only) exceeds the threshold
    bool has_source = false;
    for (int k = 0; k < P.bg->n_terms() && !has_source; ++k)
      has_source = P.bg->kind(k) == "loop" || P.bg->kind(k) == "dipole";
    if (has_source) {
      std::set<std::string> winding_regions;
      for (const auto& w : d.windings) winding_regions.insert(w.region);
      const mfem::IntegrationRule& irs = mfem::IntRules.Get(mfem::Geometry::TETRAHEDRON, 2 * P.order);
      // a superconductor sees the background through its surface only: its surface elements
      std::vector<char> sc_surface(nser, 0);
      for (int f = 0; f < P.serial->GetNumFaces(); ++f) {
        int e1 = -1, e2 = -1;
        P.serial->GetFaceElements(f, &e1, &e2);
        if (e1 < 0 || e2 < 0 || ser_sc(e1) == ser_sc(e2)) continue;
        sc_surface[ser_sc(e1) ? e1 : e2] = 1;
      }
      std::map<std::string, double> near_value, near_threshold;
      mfem::Vector xq(3);
      mfem::Array<int> vv;
      for (int s2 = 0; s2 < nser; ++s2) {
        if ((shell.attr > 0 && P.ser_attr[s2] == shell.attr) || ser_region[s2] == "air") continue;
        if (ser_mat[s2]->kind == spec::MaterialKind::Vacuum && !winding_regions.count(ser_region[s2])) continue;
        P.serial->GetElementVertices(s2, vv);
        double h = 0, dmin = std::numeric_limits<double>::infinity();
        int term = -1;
        auto nearest = [&](const double* x) {
          for (int k = 0; k < P.bg->n_terms(); ++k) {
            const double dk = P.bg->term_source_distance(k, x);
            if (dk < dmin) dmin = dk, term = k;
          }
        };
        for (int i = 0; i < vv.Size(); ++i) {
          const double* a = P.serial->GetVertex(vv[i]);
          nearest(a);
          for (int j = i + 1; j < vv.Size(); ++j) {
            const double* b2 = P.serial->GetVertex(vv[j]);
            h = std::max(h, std::sqrt((a[0] - b2[0]) * (a[0] - b2[0]) + (a[1] - b2[1]) * (a[1] - b2[1]) +
                                      (a[2] - b2[2]) * (a[2] - b2[2])));
          }
        }
        mfem::ElementTransformation* T = P.serial->GetElementTransformation(s2);
        double gmax = 0, bmax = 0;
        for (int q = 0; q < irs.GetNPoints(); ++q) {
          T->Transform(irs.IntPoint(q), xq);
          nearest(xq.GetData());
        }
        // an interior element of a superconductor: a source point inside a tetrahedron is within 0.61 of its
        // diameter of a vertex, so one diameter catches a source that may run inside the body
        const bool interior = ser_sc(s2) && !sc_surface[s2];
        if (interior && dmin < h)
          throw Error(strcat("the background's ", P.bg->kind(term), " (", P.bg->term_path(term), ") passes ", dmin,
                             " m from an interior element of the superconductor '", ser_region[s2], "' (", h,
                             " m across): within one element diameter, so it may run inside the body"),
                      P.bg->term_path(term),
                      "Move the source out of the superconductor. If it lies outside, the body's interior elements are "
                      "coarser than its distance from the body: refine them (the region's mesh_size).",
                      model::codes::background_source_in_material,
                      json{{"region", ser_region[s2]}, {"distance_m", dmin}, {"element_size_m", h}, {"term", term},
                           {"interior_element", true}}
                          .dump());
        if (!interior && dmin < 2 * h)
          throw Error(strcat("the background's ", P.bg->kind(term), " (", P.bg->term_path(term), ") passes ", dmin,
                             " m from an element of the region '", ser_region[s2], "' (", h,
                             " m across): within two element diameters of material, where its field is singular or "
                             "not resolved"),
                      P.bg->term_path(term),
                      "Move the loop or dipole away from the material, or give that source as a meshed winding.",
                      model::codes::background_source_in_material,
                      json{{"region", ser_region[s2]}, {"distance_m", dmin}, {"element_size_m", h}, {"term", term},
                           {"interior_element", false}}
                          .dump());
        if (interior) continue;
        for (int q = 0; q < irs.GetNPoints(); ++q) {
          T->Transform(irs.IntPoint(q), xq);
          double G[9], bq[3];
          P.bg->gradB(xq.GetData(), G);
          P.bg->eval(xq.GetData(), bq, nullptr);
          double g2 = 0;
          for (double v : G) g2 += v * v;
          gmax = std::max(gmax, std::sqrt(g2));
          bmax = std::max(bmax, std::sqrt(bq[0] * bq[0] + bq[1] * bq[1] + bq[2] * bq[2]));
        }
        if (bmax > 0) near_value[ser_region[s2]] = std::max(near_value[ser_region[s2]], h * gmax / bmax);
        near_threshold[ser_region[s2]] =
            ser_sc(s2) ? bgsrc::kSourceResolutionThresholdSuperconductor : bgsrc::kSourceResolutionThreshold3D;
      }
      json all = json::array(), regs = json::array();
      std::vector<std::string> names;
      std::string list;
      for (const auto& [reg, v] : near_value) {
        const double t = near_threshold.at(reg);
        all.push_back({{"region", reg}, {"value", v}, {"threshold", t}});
        if (!(v > t)) continue;
        regs.push_back({{"region", reg}, {"value", v}, {"threshold", t}});
        names.push_back(reg);
        list += strcat(list.empty() ? "" : ", ", "'", reg, "' ", v, " above ", t);
      }
      bg_source_resolution = {{"regions", all}};
      if (!names.empty())
        add_finding(warning_finding(Error(
            strcat("an analytic background source is close enough to the region", names.size() > 1 ? "s " : " ",
                   quoted_list(names), " that the elements there may not resolve its field (h |grad B| / |B|: ", list,
                   ")"),
            "/background",
            bgsrc::kSourceNearMaterialHint,
            model::codes::background_source_near_material, json{{"regions", regs}}.dump())));
    }
  }
  // ------------------------------------------------------------ outer boundary
  mfem::Array<int> bdr(pm.bdr_attributes.Max());
  bdr = 0;
  if (pm.bdr_attributes.Size()) {
    for (int i = 0; i < bdr.Size(); ++i) if (i + 1 == axi::kOuterAttr) bdr[i] = 1;
  }
  mfem::Array<int> outer_tdofs;
  fes.GetEssentialTrueDofs(bdr, outer_tdofs);

  // ------------------------------------------------------------ bodies and cohomology lifts
  struct Body {
    std::vector<std::string> names;
    std::vector<int> elements;         // local elements
    std::vector<int> ser_elements;     // serial elements
    std::vector<mfem::Vector> lifts;   // per generator, full ND_p L-vector values (body DOFs; the ND1 -> ND_p prolongation also fills neighbouring free DOFs, which are solved again)
    std::vector<double> period_az;     // azimuthal period of each generator
    std::vector<int> geo_type;         // -1: cohomology basis; 0/1: geometric azimuthal/poloidal cut
  };
  std::vector<int> body_static_ser;  // serial element -> static body
  auto build_bodies = [&](bool rf, std::vector<int>& body_of, std::vector<int>* body_ser_out = nullptr) {
    int nb = 0;
    std::vector<int> body_ser = bodies_of(*P.serial, [&](int s2) { return ser_sc(s2) || (rf && ser_cond(s2)); }, nb);
    body_of.assign(ne, -1);
    for (int e = 0; e < ne; ++e) body_of[e] = body_ser[P.loc2ser[e]];
    std::vector<Body> bodies(nb);
    for (int e = 0; e < ne; ++e) if (body_of[e] >= 0) bodies[body_of[e]].elements.push_back(e);
    for (int s2 = 0; s2 < nser; ++s2) if (body_ser[s2] >= 0) bodies[body_ser[s2]].ser_elements.push_back(s2);
    if (body_ser_out) *body_ser_out = body_ser;
    for (int b = 0; b < nb; ++b) {
      std::set<std::string> nm;
      for (int s2 : bodies[b].ser_elements) nm.insert(ser_region[s2]);
      bodies[b].names.assign(nm.begin(), nm.end());
      std::vector<char> in(nser, 0);
      for (int s2 : bodies[b].ser_elements) in[s2] = 1;
      auto coh = topo::cohomology_h1(*P.serial, in);
      AxisFrame frame;  // a superconductor `axis` sets the body's axis of revolution (default: z)
      for (auto& sc : d.superconductors)
        if (sc.has_axis && std::find(bodies[b].names.begin(), bodies[b].names.end(), sc.body) != bodies[b].names.end())
          frame = AxisFrame(sc.axis_origin, sc.axis_direction);
      auto cuts = geometric_cuts(*P.serial, in, frame);
      std::vector<int> gtype;
      if (coh.betti1 > 0 && static_cast<int>(cuts.size()) == coh.betti1) {
        coh.cochains.clear();
        for (auto& c : cuts) { coh.cochains.push_back(c.h); gtype.push_back(c.type); }  // exact unit periods, known types
        log(2, strcat("body ", bodies[b].names.front(), ": using ", cuts.size(), " geometric cut cochain(s)"));
      } else if (coh.betti1 > 0) {
        log(1, strcat("body ", bodies[b].names.front(), ": b1 = ", coh.betti1, " but ", cuts.size(),
                      " closed geometric cuts; using the cohomology basis (normalization approximate)"));
      }
      for (auto& h : coh.cochains) {
        // unit period: in the tree gauge the cotree values are periods of fundamental loops,
        // integer multiples of the generator period; take the smallest nonzero magnitude.
        const double gmin = unit_period(h);
        if (gmin > 0) for (double& v : h) v /= gmin;
        // serial ND1 field from the cochain (edge DOF = cochain value in the global edge orientation)
        mfem::GridFunction g1(P.fes1s.get());
        g1 = 0.0;
        mfem::Array<int> dofs;
        for (int ed = 0; ed < P.serial->GetNEdges(); ++ed) {
          if (h[ed] == 0.0) continue;
          P.fes1s->GetEdgeDofs(ed, dofs);
          int dd = dofs[0];
          if (dd >= 0) g1(dd) = h[ed];
          else g1(-1 - dd) = -h[ed];
        }
        // azimuthal period: int h.phi dV / int dV/(2 pi rho)  (z axis through the origin), on the serial mesh
        double num = 0, den = 0;
        mfem::Vector hv(3), x(3);
        for (int e : bodies[b].ser_elements) {
          mfem::ElementTransformation* T = P.serial->GetElementTransformation(e);
          const auto& ir = mfem::IntRules.Get(P.serial->GetElementBaseGeometry(e), 4);
          for (int q = 0; q < ir.GetNPoints(); ++q) {
            T->SetIntPoint(&ir.IntPoint(q));
            T->Transform(ir.IntPoint(q), x);
            g1.GetVectorValue(*T, ir.IntPoint(q), hv);
            double rho = std::hypot(x(0), x(1));
            if (rho < 1e-12) continue;
            double w = ir.IntPoint(q).weight * T->Weight();
            num += w * (-hv(0) * x(1) + hv(1) * x(0)) / rho;
            den += w / (2 * pi * rho);
          }
        }
        double paz = den > 0 ? num / den : 0.0;
        const int gt = gtype.empty() ? -1 : gtype[bodies[b].lifts.size()];
        if (gt == 0) paz = 1.0;        // geometric azimuthal cut: period exactly +1 about +z
        else if (gt == 1) paz = 0.0;   // geometric poloidal cut
        bodies[b].geo_type.push_back(gt);
        // project onto the partitioned ND_p space (exact: ND1 is a subspace)
        mfem::ParGridFunction gp(P.fes.get());
        SerialFieldCoefficient g1c(*P.serial, g1, P.loc2ser);
        gp.ProjectCoefficient(g1c);
        bodies[b].lifts.push_back(gp);
        bodies[b].period_az.push_back(paz);
      }
      log(2, strcat("body ", bodies[b].names.front(), ": ", bodies[b].ser_elements.size(), " elements, b1 = ", coh.betti1,
                    " (", coh.parameters, " parameters)"));
    }
    return bodies;
  };

  // background: body DOFs of the reaction field are -Pi(A_bg) (plus the cohomology lifts), so that the total field
  // vanishes inside superconductors. True-DOF vector. A_bg is continuous, so each DOF of the interpolant has one value
  // whichever element evaluates it: every rank evaluates every body DOF it holds (marked on any rank, as the essential
  // set is), from a body element when it has one, else from another element that holds the DOF, and each true DOF
  // takes its owner's copy (the restriction R of the space). Summing the copies with P^T and dividing by their count is
  // not the restriction for order >= 2: on a triangle shared by two ranks, P maps the owner's face DOFs to the other
  // rank's copies by a 2x2 orientation block (MFEM's ND_DofTransformation::GetFaceTransform), not by the identity.
  auto bg_body_offset = [&](const std::vector<int>& body_of) {
    mfem::Vector tv(fes.GetTrueVSize());
    tv = 0.0;
    if (!P.bg) return tv;
    class BgA : public mfem::VectorCoefficient {
     public:
      explicit BgA(const Model3D::Impl& p) : mfem::VectorCoefficient(3), p_(p) {}
      void Eval(mfem::Vector& V, mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip) override {
        mfem::Vector x(3);
        T.Transform(ip, x);
        double b[3], a[3];
        p_.bg_at(x, b, a);
        V.SetSize(3);
        for (int k = 0; k < 3; ++k) V(k) = a[k];
      }
     private:
      const Model3D::Impl& p_;
    } bga(P);
    mfem::Array<int> mark(fes.GetVSize()), dofs;
    mark = 0;
    for (int e = 0; e < ne; ++e) {
      if (body_of[e] < 0) continue;
      fes.GetElementDofs(e, dofs);
      for (int dd : dofs) mark[dd >= 0 ? dd : -1 - dd] = 1;
    }
    fes.Synchronize(mark);  // DOFs shared with body elements of other ranks
    mfem::Vector val(fes.GetVSize());
    val = 0.0;
    std::vector<char> have(fes.GetVSize(), 0);
    mfem::Array<int> vd;
    mfem::Vector vals;
    mfem::DofTransformation dt;
    // first the body elements, then any other element that holds a marked DOF no local body element holds
    for (const bool body_pass : {true, false}) {
      for (int e = 0; e < ne; ++e) {
        if ((body_of[e] >= 0) != body_pass) continue;
        fes.GetElementVDofs(e, vd, dt);
        if (!body_pass) {
          bool needed = false;
          for (int k : vd) {
            const int i = k >= 0 ? k : -1 - k;
            needed = needed || (mark[i] && !have[i]);
          }
          if (!needed) continue;
        }
        vals.SetSize(vd.Size());
        fes.GetFE(e)->Project(bga, *pm.GetElementTransformation(e), vals);
        if (!dt.IsIdentity()) dt.TransformPrimal(vals);  // face DOFs of order >= 2 Nedelec tetrahedra
        for (int k = 0; k < vd.Size(); ++k) {
          const int i = vd[k] >= 0 ? vd[k] : -1 - vd[k];
          if (!body_pass && (!mark[i] || have[i])) continue;
          val(i) = vd[k] >= 0 ? vals(k) : -vals(k);
          have[i] = 1;
        }
      }
    }
    for (int i = 0; i < fes.GetVSize(); ++i) {
      if (!mark[i]) continue;
      const int t = fes.GetLocalTDofNumber(i);  // this rank owns DOF i
      if (t >= 0) tv(t) = -val(i);
    }
    return tv;
  };

  // essential true DOFs: outer boundary + every DOF of body elements
  auto essential = [&](const std::vector<int>& body_of, mfem::Array<int>& ess) {
    mfem::Array<int> mark(fes.GetVSize());
    mark = 0;
    mfem::Array<int> dofs;
    for (int e = 0; e < ne; ++e) {
      if (body_of[e] < 0) continue;
      fes.GetElementDofs(e, dofs);
      for (int dd : dofs) mark[dd >= 0 ? dd : -1 - dd] = 1;
    }
    fes.Synchronize(mark);  // DOFs shared with body elements of other ranks
    std::set<int> s(outer_tdofs.begin(), outer_tdofs.end());
    for (int i = 0; i < fes.GetVSize(); ++i) {
      if (!mark[i]) continue;
      int t = fes.GetLocalTDofNumber(i);
      if (t >= 0) s.insert(t);
    }
    ess.SetSize(0);
    for (int t : s) ess.Append(t);
  };

  // linear solve: given essential values (in x) and RHS form b, return the solution
  // quadrature for field-dependent reluctivities (all elements are tetrahedra)
  const mfem::IntegrationRule& irq = mfem::IntRules.Get(mfem::Geometry::TETRAHEDRON, 2 * P.order + 1);
  mfem::ParBilinearForm a(&fes);
  if (shell.attr > 0) {
    auto* cc = new mfem::CurlCurlIntegrator(base_nu);
    cc->SetIntRule(&irq);
    a.AddDomainIntegrator(cc);
  } else {
    a.AddDomainIntegrator(new mfem::CurlCurlIntegrator(nu));
  }
  a.AddDomainIntegrator(new mfem::VectorFEMassIntegrator(eps));
  a.Assemble();
  if (!P.operator_terms.empty())
    for (auto& t : P.operator_terms)
      if (t.add_operator) t.add_operator(a.SpMat(), OperatorTerms::linear);
  a.Finalize();
  std::unique_ptr<mfem::HypreParMatrix> Kfull(a.ParallelAssemble());
  mfem::HypreParMatrix* Kcur = Kfull.get();   // operator for reactions (secant operator in the pickup mode)
  mfem::MatrixCoefficient* cur_nu_mat = nullptr;  // tangent/secant reluctivity (null: linear nu)
  int op_epoch = 0;                               // bumped by set_nu_mat: invalidates the solver cache
  int cur_kind = OperatorTerms::linear;           // the kind of cur_nu_mat, for the extra operator terms
  auto set_nu_mat = [&](mfem::MatrixCoefficient* m, int kind = OperatorTerms::linear) {
    cur_nu_mat = m;
    cur_kind = m ? kind : static_cast<int>(OperatorTerms::linear);
    ++op_epoch;
  };
  int total_its = 0;
  double max_rel_res = 0;
  // ---- divergence cleaning of right-hand sides: remove components along discrete gradients
  // of H1 functions that vanish on the essential set (numerical incompatibility of J).
  mfem::H1_FECollection h1c(P.order, 3);
  mfem::ParFiniteElementSpace h1(&pm, &h1c);
  mfem::ParDiscreteLinearOperator gradop(&h1, &fes);
  gradop.AddDomainInterpolator(new mfem::GradientInterpolator);
  gradop.Assemble();
  gradop.Finalize();
  std::unique_ptr<mfem::HypreParMatrix> G(gradop.ParallelAssemble());
  mfem::ParBilinearForm mform(&fes);
  mfem::ConstantCoefficient one(1.0);
  mform.AddDomainIntegrator(new mfem::VectorFEMassIntegrator(one));
  mform.Assemble();
  mform.Finalize();
  std::unique_ptr<mfem::HypreParMatrix> Mnd(mform.ParallelAssemble());
  mfem::ParBilinearForm meform(&fes);  // the gauge mass itself (eps varies per element)
  meform.AddDomainIntegrator(new mfem::VectorFEMassIntegrator(eps));
  meform.Assemble();
  meform.Finalize();
  std::unique_ptr<mfem::HypreParMatrix> Meps(meform.ParallelAssemble());
  // Everything in the cleaning that does not depend on the right-hand side: the H1 operator with its
  // essential rows eliminated, its AMG preconditioner, the body-gradient modes and their Gram matrix. All of
  // it is shared by the repeated solves of one phase (the lift solves, each Newton step), where it would
  // otherwise cost an AMG setup and one H1 solve per body per linear solve.
  struct CleanCache {
    std::vector<int> body;
    mfem::Array<int> ess, ess_h1;
    bool valid = false;
    std::unique_ptr<mfem::HypreParMatrix> L, Le;
    std::unique_ptr<mfem::HypreBoomerAMG> amg;
    std::unique_ptr<mfem::HyprePCG> pcg;
    std::vector<mfem::Vector> gk, Mg;
    Eigen::FullPivLU<Eigen::MatrixXd> lu;
    int nbody = 0;
    void clear() {
      pcg.reset();
      amg.reset();
      Le.reset();
      L.reset();
      gk.clear();
      Mg.clear();
      ess_h1.SetSize(0);
      nbody = 0;
      valid = false;
    }
  } cc;
  auto& clean_cache = cc;  // (a Newton stage's own `cc` is its curl-curl integrator)
  auto clean = [&](const std::vector<int>& body_of, const mfem::Array<int>& ess_nd, mfem::Vector& B) {
    bool cc_same = so.reuse && cc.valid && cc.body == body_of && cc.ess.Size() == ess_nd.Size() &&
                   std::equal(ess_nd.begin(), ess_nd.end(), cc.ess.begin());
    // every rank must agree: the setup below runs MPI collectives, and a rank whose own essential DOFs did
    // not change may still have neighbours whose did
    cc_same = allmax(cc_same ? 0.0 : 1.0) == 0.0;
    if (!cc_same) {
      cc.clear();
      cc.body = body_of;
      cc.ess = ess_nd;
      // H1 essential: outer boundary + DOFs of body elements
      {
        mfem::Array<int> ob;
        h1.GetEssentialTrueDofs(bdr, ob);
        std::set<int> sset(ob.begin(), ob.end());
        mfem::Array<int> mk(h1.GetVSize()), dofs;
        mk = 0;
        for (int e = 0; e < ne; ++e) {
          if (body_of.empty() || body_of[e] < 0) continue;
          h1.GetElementDofs(e, dofs);
          for (int dd : dofs) mk[dd] = 1;
        }
        h1.Synchronize(mk);
        for (int dd = 0; dd < h1.GetVSize(); ++dd) {
          if (!mk[dd]) continue;
          int t = h1.GetLocalTDofNumber(dd);
          if (t >= 0) sset.insert(t);
        }
        for (int t : sset) cc.ess_h1.Append(t);
      }
      cc.L.reset(mfem::RAP(Mnd.get(), G.get()));
      ensure_diagonal(cc.L, cc.ess_h1);
      cc.Le.reset(cc.L->EliminateRowsCols(cc.ess_h1));
      cc.amg = std::make_unique<mfem::HypreBoomerAMG>(*cc.L);
      cc.amg->SetPrintLevel(0);
      cc.pcg = std::make_unique<mfem::HyprePCG>(*cc.L);
      cc.pcg->SetTol(1e-12);
      cc.pcg->SetMaxIter(500);
      cc.pcg->SetPrintLevel(0);
      cc.pcg->SetPreconditioner(*cc.amg);
      // Each eliminated body k also leaves a discrete harmonic gradient G u_k (u_k = 1 on body k, 0 on the
      // outer boundary and the other bodies) in the null space of the constrained curl-curl operator; only
      // eps regularizes it. Sources carry no net current into a body, so remove the round-off component.
      for (int bo : body_of) cc.nbody = std::max(cc.nbody, bo + 1);
      cc.nbody = static_cast<int>(allmax(cc.nbody));  // bodies absent on this rank still enter the Gram system
      if (cc.nbody > 0) {
        const int nbody = cc.nbody;
        cc.gk.resize(nbody);
        cc.Mg.resize(nbody);
        std::vector<std::vector<int>> nodes(nbody);
        {
          mfem::Array<int> dofs;
          for (int k = 0; k < nbody; ++k) {
            mfem::Array<int> mk(h1.GetVSize());
            mk = 0;
            for (int e = 0; e < ne; ++e) {
              if (body_of[e] != k) continue;
              h1.GetElementDofs(e, dofs);
              for (int dd : dofs) mk[dd] = 1;
            }
            h1.Synchronize(mk);
            for (int dd = 0; dd < h1.GetVSize(); ++dd) {
              if (!mk[dd]) continue;
              int t = h1.GetLocalTDofNumber(dd);
              if (t >= 0) nodes[k].push_back(t);
            }
          }
        }
        for (int k = 0; k < nbody; ++k) {
          mfem::Vector u(h1.GetTrueVSize()), rhs(h1.GetTrueVSize());
          u = 0.0;
          rhs = 0.0;
          for (int t : nodes[k]) u(t) = 1.0;
          cc.L->EliminateBC(*cc.Le, cc.ess_h1, u, rhs);  // rhs = -Le u on free rows, u on essential rows
          cc.pcg->Mult(rhs, u);
          cc.gk[k].SetSize(fes.GetTrueVSize());
          G->Mult(u, cc.gk[k]);
          cc.Mg[k].SetSize(fes.GetTrueVSize());
          Mnd->Mult(cc.gk[k], cc.Mg[k]);
          for (int i : ess_nd) cc.Mg[k](i) = 0.0;
        }
        Eigen::MatrixXd Gm(nbody, nbody);
        for (int j = 0; j < nbody; ++j)
          for (int k = 0; k < nbody; ++k) Gm(j, k) = gdot(cc.gk[j], cc.Mg[k]);
        cc.lu.compute(Gm);
      }
      cc.valid = true;
    }
    mfem::Vector Bt(B);
    for (int i : ess_nd) Bt(i) = 0.0;
    const double nb0 = gnorm(Bt);
    mfem::Vector c(h1.GetTrueVSize());
    G->MultTranspose(Bt, c);
    for (int i : cc.ess_h1) c(i) = 0.0;
    mfem::Vector phi(h1.GetTrueVSize());
    phi = 0.0;
    cc.pcg->Mult(c, phi);
    {
      int it;
      cc.pcg->GetNumIterations(it);
      if (it >= 500)
        warnings.push_back("divergence cleaning: the H1 solve reached its iteration cap; results may be inaccurate." +
                           worst_elements_note(P));
    }
    mfem::Vector g(fes.GetTrueVSize()), y(fes.GetTrueVSize());
    G->Mult(phi, g);
    Mnd->Mult(g, y);
    std::vector<char> ess(B.Size(), 0);
    for (int i : ess_nd) ess[i] = 1;
    for (int i = 0; i < B.Size(); ++i) if (!ess[i]) B(i) -= y(i);
    if (cc.nbody > 0) {
      Eigen::VectorXd r(cc.nbody);
      mfem::Vector Bf(B);
      for (int i : ess_nd) Bf(i) = 0.0;
      for (int j = 0; j < cc.nbody; ++j) r(j) = gdot(cc.gk[j], Bf);
      Eigen::VectorXd cf = cc.lu.solve(r);
      for (int k = 0; k < cc.nbody; ++k)
        for (int i = 0; i < B.Size(); ++i)
          if (!ess[i]) B(i) -= cf(k) * cc.Mg[k](i);
    }
    mfem::Vector Bc(B);
    for (int i : ess_nd) Bc(i) = 0.0;
    log(2, strcat("  divergence cleaning: |b| ", nb0, " -> ", gnorm(Bc)));
  };
  const std::vector<int>* cur_body_of = nullptr;
  // Operator and preconditioner of the last solve. Successive solves often share both (the lift solves of
  // solve_with_bodies, the extra lift solves of a Newton step, the pickup solves): assembly and the AMS
  // setup cost more than the iterations, so they are reused whenever the operator and the essential set
  // are unchanged. Two epochs: the operator's (`op_epoch`, bumped whenever the reluctivity of the operator changes;
  // the operator is eliminated once per epoch) and the hierarchy's (the operator epoch it was built for). By default a
  // hierarchy is built for every operator epoch. A Newton stage with solver.static.linear may keep a hierarchy built
  // for an earlier operator (lagging) or build it on another matrix than the operator (the isotropic secant): PCG
  // needs a symmetric positive definite preconditioner, not the operator's own. The hierarchy's matrix then lives in
  // `Apc` (AMS applies its smoother with the matrix it was built on).
  struct SolverCache {
    std::unique_ptr<mfem::HypreParMatrix> Ap, Ae;  // the operator (eliminated) and its eliminated part
    std::unique_ptr<mfem::HypreParMatrix> Apc;     // the hierarchy's matrix when it is not Ap (eliminated)
    std::unique_ptr<mfem::HypreAMS> ams;
    std::unique_ptr<FreeDofSolver> pcfree;
    mfem::Array<int> ess, pc_ess;
    int epoch = -1;     // the operator's epoch
    int pc_epoch = -1;  // the operator epoch the hierarchy was built for
    void clear_hierarchy() {  // destruction order: each object references the next one
      pcfree.reset();
      ams.reset();
      Apc.reset();
      pc_epoch = -1;
    }
  } cache;
  // The requests of a Newton stage with solver.static.linear for its next solves (reset after each step):
  //   handed: the operator of the current epoch, assembled by the caller (moved into the cache instead of assembling
  //     it again: the same integrators and quadrature give the same matrix);
  //   pc_keep: keep the existing hierarchy although the operator changed (lagging);
  //   pc_rebuild: build a new hierarchy although the operator did not change (a failed solve on a kept one);
  //   pc_matrix: build the next hierarchy on this matrix (the secant operator; not eliminated yet).
  std::unique_ptr<mfem::HypreParMatrix> handed_op, pc_matrix;
  int handed_epoch = -1;
  bool pc_keep = false, pc_rebuild = false;
  json solve_log = json::array();
  json body_constraint_solves = json::array();
  // A solve's options other than every solve's (solver.static.linear in the Newton stages): a relative tolerance
  // (<= 0: so.tol), a Krylov method (-1: so.fgmres; 0 PCG; 1 FGMRES), and an explicit AMS setup before the Krylov
  // iterations (so that its time is measured apart; hypre's AMS setup reads neither the right-hand side nor the
  // initial guess, so the solve is unchanged).
  struct SolveCall {
    double tol = 0;
    int krylov = -1;
    bool timed_setup = false;
    bool quiet_failure = false;  // a failure is the caller's to handle (it repeats the solve): no warning, not counted
    int maxit = 0;               // > 0: the Krylov iteration cap of this solve (else so.maxit)
  };
  // What the last solve did (the same on every rank: Krylov counts and norms are global).
  struct LastSolve {
    int iterations = 0;
    double relative_residual = 0;   // true: |A x - b| / |b|
    double tolerance = 0;
    bool built = false;             // a hierarchy was built for it
    bool built_on_given = false;    // ... on the matrix given for it (the secant), not on the operator
    double setup_s = 0, krylov_s = 0, assembly_s = 0;
  } last_solve;
  // linear solve: x carries the essential values (and the initial guess); Btrue is the assembled right-hand
  // side as a true-dof vector (ParLinearForm::ParallelAssemble). With `aside`, a solve outside the design's own
  // problem (the gauge-bias estimate): its iterations and residual go there instead of the solver totals and log
  // (its time stays in the phase's timing), and its caller reports a failure.
  // A solve at the fixed tolerance so.tol fails when its true relative residual is not below 1e-6. A looser solve (an
  // inexact Newton step) fails only when the Krylov method did not converge within so.maxit and its true relative
  // residual is not below max(1e-6, its tolerance); a looser solve that did not fail raises no warning and is left
  // out of solver.max_relative_residual (the Newton record has its residual).
  bool last_solve_ok = true;  // the last solve did not fail (the same on every rank)
  bool last_solve_not_finite = false;  // the last system was not finite (not solved): its operator or load holds a NaN
  int solves_failed = 0;      // the design's own solves that failed
  auto solve = [&](const mfem::Array<int>& ess, mfem::ParGridFunction& x, const mfem::Vector& Btrue,
                   json* aside = nullptr, const SolveCall* call = nullptr) {
    const double t0 = timer.seconds();
    const SolveCall dflt;
    const SolveCall& sc = call ? *call : dflt;
    auto same_set = [](const mfem::Array<int>& a, const mfem::Array<int>& b) {
      return a.Size() == b.Size() && std::equal(a.begin(), a.end(), b.begin());
    };
    bool same = so.reuse && cache.epoch == op_epoch && same_set(cache.ess, ess);
    same = allmax(same ? 0.0 : 1.0) == 0.0;  // all ranks or none (collectives; global essential set)
    // the hierarchy: the one built for this operator epoch, or a kept one (lagging), unless a rebuild is asked for
    bool same_pc = so.reuse && cache.ams && same_set(cache.pc_ess, ess) && !pc_rebuild &&
                   (cache.pc_epoch == op_epoch || pc_keep);
    same_pc = allmax(same_pc ? 0.0 : 1.0) == 0.0;
    double t_setup = 0;
    last_solve.built = last_solve.built_on_given = false;
    last_solve.setup_s = last_solve.assembly_s = 0;
    if (!same_pc) cache.clear_hierarchy();
    if (!same) {
      if (same_pc && !cache.Apc) cache.Apc = std::move(cache.Ap);  // the kept hierarchy was built on the old operator
      cache.Ae.reset();
      cache.Ap.reset();
      cache.ess = ess;
      cache.epoch = op_epoch;
      if (handed_op && handed_epoch == op_epoch) {
        cache.Ap = std::move(handed_op);
      } else {
        const double ta = timer.seconds();
        mfem::ParBilinearForm a2(&fes);
        if (cur_nu_mat || shell.attr > 0) {
          auto* cc = new mfem::CurlCurlIntegrator(cur_nu_mat ? *cur_nu_mat : static_cast<mfem::MatrixCoefficient&>(base_nu));
          cc->SetIntRule(&irq);
          a2.AddDomainIntegrator(cc);
        } else {
          a2.AddDomainIntegrator(new mfem::CurlCurlIntegrator(nu));
        }
        a2.AddDomainIntegrator(new mfem::VectorFEMassIntegrator(eps));
        a2.Assemble();
        if (!P.operator_terms.empty())
          for (auto& t : P.operator_terms)
            if (t.add_operator) t.add_operator(a2.SpMat(), cur_kind);
        a2.Finalize();
        cache.Ap.reset(a2.ParallelAssemble());
        last_solve.assembly_s = timer.seconds() - ta;
      }
      handed_op.reset();
      ensure_diagonal(cache.Ap, ess);
      cache.Ae.reset(cache.Ap->EliminateRowsCols(ess));
    }
    if (!same_pc) {
      const double tp = timer.seconds();
      cache.pc_ess = ess;
      cache.pc_epoch = op_epoch;
      if (pc_matrix) {  // the hierarchy on another matrix (the secant operator), eliminated alike
        last_solve.built_on_given = true;
        cache.Apc = std::move(pc_matrix);
        ensure_diagonal(cache.Apc, ess);
        delete cache.Apc->EliminateRowsCols(ess);
      }
      cache.ams = std::make_unique<mfem::HypreAMS>(cache.Apc ? *cache.Apc : *cache.Ap, &fes);
      cache.ams->SetPrintLevel(so.print);
      if (so.singular) cache.ams->SetSingularProblem();
      {  // AMS options (the values below are hypre's/MFEM's defaults unless overridden)
        AXMP_REQUIRE(so.cycle >= 10 && so.cycle <= 14, "AXMP_AMS_CYCLE must be 10..14", "",
                    "MFEM builds AMS's interpolation matrices for that family of cycle types; the others "
                    "need a single Pi block and crash.");
        HYPRE_Solver h = *cache.ams;
        HYPRE_AMSSetCycleType(h, so.cycle);
        HYPRE_AMSSetSmoothingOptions(h, so.rlx, so.sweeps, 1.0, 1.0);
        HYPRE_AMSSetAlphaAMGOptions(h, so.amg_coarsen, so.agg, so.amg_relax, so.theta, 6, 4);
        HYPRE_AMSSetBetaAMGOptions(h, so.amg_coarsen, so.agg, so.amg_relax, so.theta, 6, 4);
        // the coarsest level too: MFEM sets it to its own default, l1-Jacobi (18) when hypre runs on a GPU and 8 on the
        // host, which is this default
        HYPRE_AMSSetAlphaAMGCoarseRelaxType(h, so.amg_relax);
        HYPRE_AMSSetBetaAMGCoarseRelaxType(h, so.amg_relax);
      }
      if (so.ess_proj) cache.pcfree = std::make_unique<FreeDofSolver>(*cache.ams, cache.pc_ess);
      if (sc.timed_setup) {
        mfem::Vector b0(fes.GetTrueVSize()), x0(fes.GetTrueVSize());
        b0 = 0.0;
        x0 = 0.0;
        cache.ams->Setup(b0, x0);
      }
      last_solve.built = true;
      last_solve.setup_s = timer.seconds() - tp;
    }
    pc_matrix.reset();
    pc_rebuild = false;
    t_setup = timer.seconds() - t0;
    mfem::HypreParMatrix& A = *cache.Ap;
    mfem::Vector X(fes.GetTrueVSize()), B(Btrue);
    x.GetTrueDofs(X);
    A.EliminateBC(*cache.Ae, ess, X, B);  // B -= Ae X on free rows, B = A(i,i) X on essential rows
    const double t_clean0 = timer.seconds();
    clean(cur_body_of ? *cur_body_of : std::vector<int>{}, ess, B);
    const double t_clean = timer.seconds() - t_clean0;
    const double tol = sc.tol > 0 ? sc.tol : so.tol;
    // a system that is not finite (a magnetic law that is not finite where the operator or the load evaluates it):
    // the Krylov solve is not run, since its check of a finite residual would stop the process; the solve fails, as
    // any failed solve (its record, the caller's quiet failure: not counted, no warning), and x keeps its value. The
    // other Krylov solve of a Newton step, the gradient projection of its direction, runs only after a solve that did
    // not fail.
    {
      mfem::Vector R0(B.Size());
      A.Mult(X, R0);
      R0 -= B;
      int ok = 1;
      for (int i = 0; i < R0.Size() && ok; ++i) ok = std::isfinite(R0(i)) ? 1 : 0;
      int all = ok;
      MPI_Allreduce(&ok, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
      last_solve_not_finite = !all;
      if (!all) {
        log(1, "  the 3D linear system is not finite: not solved");
        last_solve_ok = false;
        last_solve.iterations = 0;
        last_solve.relative_residual = std::numeric_limits<double>::quiet_NaN();
        last_solve.tolerance = tol;
        last_solve.krylov_s = 0;
        if (aside) {
          *aside = {{"iterations", 0}, {"relative_residual", nullptr}, {"converged", false}, {"not_finite", true}};
          return;
        }
        if (sc.quiet_failure) return;
        ++solves_failed;
        solve_log.push_back({{"iterations", 0}, {"relative_residual", nullptr}, {"not_finite", true}});
        warnings.push_back("a 3D linear system was not finite (a magnetic law that is not finite where it is evaluated): "
                           "it was not solved, and its result is the state it started from");
        return;
      }
    }
    mfem::Solver& pc = cache.pcfree ? static_cast<mfem::Solver&>(*cache.pcfree)
                                    : static_cast<mfem::Solver&>(*cache.ams);
    const bool loose = tol > so.tol;
    std::unique_ptr<mfem::IterativeSolver> kry;
    if (sc.krylov >= 0 ? sc.krylov == 1 : so.fgmres != 0) {
      auto* g = new mfem::FGMRESSolver(MPI_COMM_WORLD);
      g->SetKDim(50);
      kry.reset(g);
    } else {
      kry.reset(new mfem::CGSolver(MPI_COMM_WORLD));
    }
    kry->iterative_mode = true;
    kry->SetRelTol(tol);
    kry->SetMaxIter(sc.maxit > 0 ? std::min(sc.maxit, so.maxit) : so.maxit);
    kry->SetPrintLevel(so.print);
    kry->SetOperator(A);  // before SetPreconditioner: that order does not forward SetOperator to it
    kry->SetPreconditioner(pc);
    const double tk = timer.seconds();
    kry->Mult(B, X);
    last_solve.krylov_s = timer.seconds() - tk;
    const int its = kry->GetNumIterations();
    // true residual: a breakdown or stall must not pass silently
    mfem::Vector Rres(B.Size());
    A.Mult(X, Rres);
    Rres -= B;
    const double bn = gnorm(B), rel = bn > 0 ? gnorm(Rres) / bn : 0.0;
    if (loose)
      log(1, strcat("  AMS-PCG iterations: ", its, ", relative residual ", rel, " (tolerance ", tol, ")"));
    else
      log(1, strcat("  AMS-PCG iterations: ", its, ", relative residual ", rel));
    last_solve.iterations = its;
    last_solve.relative_residual = rel;
    last_solve.tolerance = tol;
    last_solve_ok = loose ? (kry->GetConverged() || rel < std::max(1e-6, tol)) : rel < 1e-6;
    if (sc.maxit > 0 && !kry->GetConverged()) last_solve_ok = false;  // a capped solve must reach its tolerance
    if (aside) {
      *aside = {{"iterations", its}, {"relative_residual", rel}, {"converged", rel < 1e-6}};
      x.SetFromTrueDofs(X);
      return;
    }
    total_its += its;
    const bool counted_failure = !last_solve_ok && !sc.quiet_failure;
    // left out of the largest residual: a loose solve that met its rule, and a failure its caller repeats
    if (!((loose && last_solve_ok) || (sc.quiet_failure && !last_solve_ok))) max_rel_res = std::max(max_rel_res, rel);
    if (counted_failure) ++solves_failed;
    solve_log.push_back({{"iterations", its}, {"relative_residual", rel}, {"setup_s", t_setup},
                         {"clean_s", t_clean}, {"solve_s", timer.seconds() - t0 - t_setup - t_clean}});
    if (!last_solve_ok) {
      if (sc.quiet_failure) {
        x.SetFromTrueDofs(X);
        return;
      }
      warnings.push_back(strcat("3D linear solve did not converge (", its, " AMS-PCG iterations, relative residual ", rel,
                                "); results are NOT reliable. A breakdown within a few iterations, or a stall at "
                                "the iteration cap, usually means the gauge regularization is too small for this "
                                "mesh (or a badly shaped element: see the mesh check below): raise AXMP_GAUGE (default 1e-12, or 1e-11 from order 3; see "
                                "docs/validation/ams_robustness.md).", worst_elements_note(P)));
    } else if (its >= so.maxit) {
      warnings.push_back(strcat("3D linear solve reached the iteration cap (", its,
                                " AMS-PCG iterations, relative residual ", rel, "); accuracy is reduced.",
                                worst_elements_note(P)));
    }
    x.SetFromTrueDofs(X);
  };
  // reaction of a solution on a lift: h^T (K u - b)   (true-dof vectors)
  auto reaction = [&](const mfem::ParGridFunction& u, const mfem::Vector* Bt, const mfem::ParGridFunction& h) {
    mfem::Vector U(fes.GetTrueVSize()), H(fes.GetTrueVSize()), KU(fes.GetTrueVSize());
    u.GetTrueDofs(U);
    h.GetTrueDofs(H);
    Kcur->Mult(U, KU);
    if (Bt) KU -= *Bt;
    return gdot(H, KU);
  };
  // Magnetic energy. mode 0: W = 1/2 int nu |curl u|^2 with the linear nu;
  // mode 1: stored energy int w(|B|) dV of a nonlinear static field (w = int_0^B H db in iron);
  // mode 2: 1/2 int nu_sec |curl u|^2 with the secant reluctivity of iron at the static field (B_tot = B_bg + curl
  // A_lab with a background and nonlinear iron); in an object-form law's elements 1/2 int curl u . K curl u with its
  // small-signal tensor K (the pickup's operator).
  // With a background and nonlinear iron only, for the reaction field u:
  // mode 3: the merit of the line search, int [w(B_tot) - w(B_bg) - nu_vac B_bg . curl u] over magnetic elements
  //   (linear: nu |curl u|^2 / 2 + (nu - nu_vac) B_bg . curl u), whose derivative in u is the residual's F; 1/2 nu_vac
  //   |curl u|^2 in vacuum and 1/2 B . nu_eff B in the shell, as mode 1. Not an energy: it is zero at u = 0, and the
  //   background magnet's energy is outside the model;
  // mode 4: the reaction secant form 1/2 int nu_sec(B_tot) |curl u|^2 (iron), 1/2 int nu |curl u|^2 elsewhere.
  auto energy = [&](const mfem::ParGridFunction& u, int mode = 0) {
    double W = 0;
    mfem::Vector c(3), cb(3);
    // mode 2: the static field of the pickup's operator (none at a static state where the law is not finite: the pickup
    // then has the linear values)
    const mfem::ParGridFunction* A_static = P.static_law_finite ? P.A_lab.get() : nullptr;
    for (int e = 0; e < ne; ++e) {
      mfem::ElementTransformation* T = pm.GetElementTransformation(e);
      const auto& ir = mfem::IntRules.Get(pm.GetElementBaseGeometry(e), 2 * P.order + 1);
      const double nu_e = nu_attr(pm.GetAttribute(e) - 1);
      const BHLaw* law = mode > 0 ? P.elem_bh[e] : nullptr;
      // the law (and, for the merit, a linear magnetic material) sees the background in this element
      const bool bge = bgnl && mode >= 2 && !in_shell(e) && magnetic_element(P.elem_bh[e], nu_e);
      for (int q = 0; q < ir.GetNPoints(); ++q) {
        T->SetIntPoint(&ir.IntPoint(q));
        u.GetCurl(*T, c);
        const double w = ir.IntPoint(q).weight * T->Weight(), B2 = c * c;
        if (in_shell(e)) {  // mapped exterior: 1/2 B . nu_eff B
          mfem::DenseMatrix K;
          shell.tensor(*T, ir.IntPoint(q), nu_e, K);
          W += 0.5 * K.InnerProduct(c, c) * w;
          continue;
        }
        double bb[3] = {0.0, 0.0, 0.0};
        if (bge) background_at(P, *T, ir.IntPoint(q), bb);
        if (mode == 3 && bge) {
          W += magnetic::energy_density_3d(law, nu_e, c.GetData(), std::sqrt(B2), B2, bb) * w;
        } else if (!law) {
          W += 0.5 * nu_e * B2 * w;
        } else if (mode == 1 || mode == 3) {
          W += magnetic::energy_density_3d(law, nu_e, c.GetData(), std::sqrt(B2), B2, nullptr) * w;
        } else if (mode == 2 && !A_static && !(object_laws && small_signal::object_law(*P.elem_mat[e]))) {
          W += 0.5 * nu_e * B2 * w;  // no static solution (or a law not finite at it): the pickup's linear values
        } else if (mode == 2) {
          if (A_static) A_static->GetCurl(*T, cb);
          else cb = 0.0;
          if (object_laws && small_signal::object_law(*P.elem_mat[e])) {  // the pickup's small-signal tensor: c.K c / 2
            double K[3][3];
            small_signal::tensor_3d(*P.elem_mat[e], *law, cb.GetData(), cb.Norml2(), bge ? bb : nullptr, K);
            double q2 = 0.0;
            for (int i = 0; i < 3; ++i)
              for (int j = 0; j < 3; ++j) q2 += c(i) * K[i][j] * c(j);
            W += 0.5 * q2 * w;
            continue;
          }
          const double nu = magnetic::secant_nu_3d(law, nu_e, cb.GetData(), cb.Norml2(), bge ? bb : nullptr);
          W += 0.5 * nu * B2 * w;
        } else {
          const double nu = magnetic::secant_nu_3d(law, nu_e, c.GetData(), std::sqrt(B2), bge ? bb : nullptr);
          W += 0.5 * nu * B2 * w;
        }
      }
    }
    if (!P.operator_terms.empty())
      for (auto& t : P.operator_terms)
        if (t.energy) W += t.energy(u, mode);
    return allsum(W);
  };

  // generic solve with bodies and masters
  struct MasterSpec {
    bool fixed;
    double value;  // fluxoid (fixed) or prescribed reaction (net current)
  };
  auto solve_with_bodies = [&](const std::vector<Body>& bodies, const std::vector<int>& body_of,
                               const std::vector<std::vector<MasterSpec>>& spec_of, const mfem::Vector& b,
                               mfem::ParGridFunction& u, json& jbodies, bool with_bg) {
    mfem::Array<int> ess;
    essential(body_of, ess);
    cur_body_of = &body_of;
    // base: fixed masters, sources (and the background offset of the body DOFs)
    u = 0.0;
    if (with_bg && P.bg) u.SetFromTrueDofs(bg_body_offset(body_of));
    std::vector<std::pair<int, int>> free;  // (body, generator)
    for (size_t bi = 0; bi < bodies.size(); ++bi) {
      for (size_t j = 0; j < bodies[bi].lifts.size(); ++j) {
        const MasterSpec& ms = spec_of[bi][j];
        if (ms.fixed) u.Add(ms.value, bodies[bi].lifts[j]);
        else free.push_back({static_cast<int>(bi), static_cast<int>(j)});
      }
    }
    solve(ess, u, b);
    const int nf = static_cast<int>(free.size());
    std::vector<double> alpha(nf, 0.0);
    if (nf > 0) {
      std::vector<std::unique_ptr<mfem::ParGridFunction>> uj(nf);
      mfem::Vector zero(fes.GetTrueVSize());
      zero = 0.0;
      for (int k = 0; k < nf; ++k) {
        uj[k] = std::make_unique<mfem::ParGridFunction>(&fes);
        *uj[k] = bodies[free[k].first].lifts[free[k].second];
        solve(ess, *uj[k], zero);
      }
      Eigen::MatrixXd R(nf, nf);
      Eigen::VectorXd r0(nf);
      for (int j = 0; j < nf; ++j) {
        const auto& hj = bodies[free[j].first].lifts[free[j].second];
        mfem::ParGridFunction hg(&fes);
        hg = hj;
        r0(j) = reaction(u, &b, hg);
        for (int k = 0; k < nf; ++k) R(j, k) = reaction(*uj[k], nullptr, hg);
      }
      Eigen::VectorXd rhs(nf);
      for (int j = 0; j < nf; ++j) rhs(j) = spec_of[free[j].first][free[j].second].value - r0(j);
      Eigen::VectorXd al;
      if (nf == 1) {
        al = R.ldlt().solve(rhs);  // Preserve the existing scalar path.
      } else {
        detail::BodyConstraintSolution cs;
        try {
          cs = detail::solve_body_constraints(R, rhs);
        } catch (const std::exception& exc) {
          throw Error(exc.what(), "/superconductors",
                      "Inspect loop independence, mesh quality and the linear-solver residuals before retrying.");
        }
        al = cs.coefficients;
        json matrix = json::array(), mapping = json::array();
        std::vector<double> initial(nf), target(nf), coefficients(nf), residual(nf);
        for (int j = 0; j < nf; ++j) {
          std::vector<double> row(nf);
          for (int k = 0; k < nf; ++k) row[k] = R(j, k);
          matrix.push_back(row);
          initial[j] = r0(j);
          target[j] = spec_of[free[j].first][free[j].second].value;
          coefficients[j] = al(j);
          residual[j] = cs.residual(j);
          mapping.push_back({{"body", free[j].first}, {"generator", free[j].second}});
        }
        body_constraint_solves.push_back({{"method", "full-pivot LU"}, {"loops", mapping},
          {"reaction_matrix_A_per_Wb", matrix}, {"initial_reactions_A", initial},
          {"target_reactions_A", target}, {"coefficients_Wb", coefficients},
          {"algebraic_residual_A", residual}, {"backward_error", cs.backward_error},
          {"relative_asymmetry", cs.asymmetry}, {"reciprocal_condition", cs.reciprocal_condition}});
      }
      for (int k = 0; k < nf; ++k) {
        alpha[k] = al(k);
        u.Add(al(k), *uj[k]);
      }
    }
    // on several ranks: how many ranks hold elements of each body (more than one: the partition cuts the body, and
    // its DOFs on the cut are shared between ranks)
    std::vector<int> body_ranks;
    if (P.nranks > 1) {
      body_ranks.resize(bodies.size());
      for (size_t bi = 0; bi < bodies.size(); ++bi) body_ranks[bi] = bodies[bi].elements.empty() ? 0 : 1;
      MPI_Allreduce(MPI_IN_PLACE, body_ranks.data(), static_cast<int>(body_ranks.size()), MPI_INT, MPI_SUM,
                    MPI_COMM_WORLD);
    }
    jbodies = json::array();
    for (size_t bi = 0; bi < bodies.size(); ++bi) {
      json gens = json::array();
      for (size_t j = 0; j < bodies[bi].lifts.size(); ++j) {
        double al = spec_of[bi][j].fixed ? spec_of[bi][j].value : 0.0;
        for (int k = 0; k < nf; ++k) if (free[k].first == (int)bi && free[k].second == (int)j) al = alpha[k];
        mfem::ParGridFunction hg(&fes);
        hg = bodies[bi].lifts[j];
        gens.push_back({{"azimuthal_period", bodies[bi].period_az[j]},
                        {"fluxoid_coefficient", al},
                        {"net_current_A", reaction(u, &b, hg)},
                        {"constraint", spec_of[bi][j].fixed ? "fixed fluxoid" : "net current"}});
        if (nf > 1) {
          mfem::Vector U(fes.GetTrueVSize()), H(fes.GetTrueVSize()), KU(fes.GetTrueVSize());
          u.GetTrueDofs(U);
          hg.GetTrueDofs(H);
          Kcur->Mult(U, KU);
          KU -= b;
          double absolute_sum = 0.;
          for (int k = 0; k < H.Size(); ++k) absolute_sum += std::abs(H(k) * KU(k));
          gens.back()["reaction_abs_sum_A"] = allsum(absolute_sum);
          if (!spec_of[bi][j].fixed) {
            gens.back()["constraint_reaction_target_A"] = spec_of[bi][j].value;
            gens.back()["constraint_reaction_residual_A"] =
                gens.back()["net_current_A"].get<double>() - spec_of[bi][j].value;
          }
        }
      }
      jbodies.push_back({{"names", bodies[bi].names}, {"elements", bodies[bi].ser_elements.size()},
                         {"betti1", bodies[bi].lifts.size()}, {"generators", gens}});
      if (P.nranks > 1) jbodies.back()["mpi_ranks"] = body_ranks[bi];
    }
  };

  // ---- nonlinear iron (static field): Newton on the body-constrained system.
  //   residual  N(u) - b,  N(u) = int nu(|B|) B . curl v + eps u . v
  //   tangent   nu_d = nu I + 2 dnu/dB^2 B B^T
  // Increments keep fixed fluxoids; prescribed net currents (free masters) are linearized as in
  // solve_with_bodies. Step length from the energy functional
  //   Pi(u) = int w(|B|) + eps/2 |u|^2 - b.u - sum_j I_j alpha_j.
  // With a background and nonlinear iron, u is the reaction field: F = H(B_bg + curl u) - nu_vac B_bg in magnetic
  // elements (linear ones too), the tangent at B_tot, the merit of energy mode 3 in place of int w(|B|), b the winding
  // load only (the background enters through F). The step is from an Armijo search on the merit
  // (newton_line_search.hpp), which never keeps a step that raises it beyond round-off. Every iteration is recorded in
  // `history`.
  // One call is one Newton stage (newton_continuation.hpp): the caller scales the drives (Bsrc, the masters' values,
  // the background) by the stage's factor; the stage starts from u and jbodies and leaves its final state there.
  // A stage ends converged, at the cap, with a line search that finds no step (Armijo: the iterate is kept and the
  // merit is checked against the residual along the step), with a failed linear solve (the iterate is kept), or with a
  // residual or merit that is not finite. `stage_index` selects the test hook's faults (stage 0 only); with
  // `first_step` the stopping test is not made before one step (the proximal gauge refresh's stages, which start at
  // a residual of the size of the gauge mass's bias).
  json newton_diag;
  const newton::Fault fault = newton::test_fault();
  // The options of the Newton stages' linear solves (solver.static.linear with its defaults filled in; the same on
  // every rank: they come from the document and the design). `record`: the record static.nonlinear.linear and the
  // per-iteration keys, written when the key is given or the steps are inexact. The default tolerance is decided by
  // the scope rule at the static solve (`fixed_because`: why a design without a written tolerance keeps the fixed one).
  struct NewtonLinear {
    bool record = false, inexact = false, secant = false, tolerance_given = false;
    int krylov = -1;  // -1: AXMP_SOLVER_FGMRES decides; 0 PCG; 1 FGMRES
    double lagging = 0, eta_max = 1e-2;
    std::string fixed_because;
  };
  NewtonLinear nlin = [&]() {
    const spec::LinearSolveSpec& ls = d.solver.statics.linear;
    NewtonLinear o;
    o.record = ls.given;
    o.tolerance_given = ls.given && ls.tolerance_given;
    o.inexact = o.tolerance_given && ls.tolerance == "eisenstat_walker";
    o.secant = ls.given && ls.preconditioner == "secant";
    o.krylov = ls.given && ls.krylov_given ? (ls.krylov == "fgmres" ? 1 : 0) : -1;
    o.lagging = ls.given ? ls.lagging : 0.0;
    o.eta_max = ls.eta_max;
    return o;
  }();
  // The forcing term's constants of the 3D Newton stages: Eisenstat and Walker's choice 2 and safeguards
  // (newton_inexact.hpp), with eta0 = eta_max = solver.static.linear.eta_max (1e-2 by default) instead of their 0.5
  // and 0.9, and never tighter than the fixed tolerance. Measured (docs/validation/ams_robustness.md, "Nonlinear static
  // solves"): with eta_max 0.9 the step solves at a sharp knee stop after one PCG iteration, a preconditioned steepest
  // descent; the merit, not the residual, is what the search decreases, so the residual rises or stalls there, choice 2
  // stays at eta_max and its fast-fall safeguard holds 0.729; descent holds and the merit falls at every step, but
  // the rate collapses and the solve does not converge (600-700 Newton steps over about 20 continuation stages,
  // against 33-57 exact steps). With 0.1 the knee at mu_r 5e4 still runs out of time; from 3e-2 to 1e-3 it converges
  // in about the exact iteration's number of steps. Under the cap the fast-fall safeguard never acts.
  const auto newton_forcing = [&]() {
    newton::Forcing f;
    f.eta0 = nlin.eta_max;
    f.eta_max = nlin.eta_max;
    f.eta_min = so.tol;
    return f;
  };
  // The cost of the Newton stages' linear solves (static.nonlinear.linear): totals over every stage of the solve
  // (continuation and refresh stages, an inexact attempt that was replaced by its fallback included), and the initial
  // guess's solves. Times are this rank's (the record reports their mean over the ranks).
  struct LinearTotals {
    int ams_setups = 0, operator_assemblies = 0, krylov_iterations = 0, lift_krylov_iterations = 0;
    int descent_retries = 0, residual_retries = 0, lagged_failures = 0, guess_krylov_iterations = 0;
    int fallback_stages = 0, fallback_discarded_steps = 0;  // refresh stages rerun; inexact steps discarded (all)
    bool fallback_solve = false;                             // the drive's stages run again with fixed steps
    double guess_s = 0, newton_s = 0, ams_setup_s = 0, krylov_s = 0, assembly_s = 0, line_search_s = 0;
  } lin_tot;
  struct StageResult {
    newton::Reason reason = newton::Reason::iteration_cap;
    bool converged = false, collapsed = false;
    int iterations = 0;
    double res = 0, rel_step = 1, collapse_slope = 0, merit = 0;
    json history = json::array(), check;
    // the largest relative change of B in the law's elements by the last accepted step (NaN: no step)
    double last_field_change = std::numeric_limits<double>::quiet_NaN();
    // an inexact attempt that did not converge, replaced by the stage again with fixed-tolerance steps
    bool fallback = false;
    newton::Reason fallback_reason = newton::Reason::converged;
    int fallback_after = 0;
  };
  // One attempt at a Newton stage; `fixed_steps` solves every step to the fixed tolerance (the fallback).
  auto newton_attempt = [&](const std::vector<Body>& bodies, const std::vector<int>& body_of,
                            const std::vector<std::vector<MasterSpec>>& spec_of, const mfem::Vector& Bsrc,
                            mfem::ParGridFunction& u, json& jbodies, int stage_index, int max_newton, double rtol,
                            bool first_step, bool fixed_steps) -> StageResult {
    StageResult out;
    mfem::Array<int> ess;
    essential(body_of, ess);
    cur_body_of = &body_of;
    const int nt = fes.GetTrueVSize();
    mfem::Vector Braw(Bsrc);
    std::vector<std::pair<int, int>> free;
    std::vector<double> alpha, target;
    for (size_t bi = 0; bi < bodies.size(); ++bi)
      for (size_t j = 0; j < bodies[bi].lifts.size(); ++j)
        if (!spec_of[bi][j].fixed) {
          free.push_back({static_cast<int>(bi), static_cast<int>(j)});
          alpha.push_back(jbodies[bi]["generators"][j]["fluxoid_coefficient"].get<double>());
          target.push_back(spec_of[bi][j].value);
        }
    const int nf = static_cast<int>(free.size());
    std::vector<mfem::Vector> H(nf);
    for (int k = 0; k < nf; ++k) {
      mfem::ParGridFunction hg(&fes);
      hg = bodies[free[k].first].lifts[free[k].second];
      H[k].SetSize(nt);
      hg.GetTrueDofs(H[k]);
    }
    auto flux_form = [&](const mfem::ParGridFunction& x, mfem::Vector& Rt) {  // int F(x) . curl v
      NuBCoefficient F(x, P.elem_bh, nu_attr, shell, bgp);
      mfem::ParLinearForm n(&fes);
      auto* li = new mfem::VectorFEDomainLFCurlIntegrator(F);
      li->SetIntRule(&irq);
      n.AddDomainIntegrator(li);
      n.Assemble();
      if (!P.operator_terms.empty())
        for (auto& t : P.operator_terms)
          if (t.add_residual) t.add_residual(x, n);
      Rt.SetSize(nt);
      n.ParallelAssemble(Rt);
    };
    auto residual = [&](const mfem::ParGridFunction& x, mfem::Vector& Rt) {
      flux_form(x, Rt);
      mfem::Vector X(nt), MX(nt);
      x.GetTrueDofs(X);
      Meps->Mult(X, MX);
      Rt += MX;
      Rt -= Braw;
    };
    auto functional = [&](const mfem::ParGridFunction& x, const std::vector<double>& al) {
      mfem::Vector X(nt), MX(nt);
      x.GetTrueDofs(X);
      Meps->Mult(X, MX);
      double Pi = energy(x, bgnl ? 3 : 1) + 0.5 * gdot(X, MX) - gdot(Braw, X);
      for (int k = 0; k < nf; ++k) Pi -= target[k] * al[k];
      return Pi;
    };
    auto free_norm = [&](const mfem::Vector& Rt) {
      mfem::Vector Rc(Rt);
      clean(body_of, ess, Rc);
      for (int i : ess) Rc(i) = 0.0;
      return gnorm(Rc);
    };
    double ref = std::max(free_norm(Braw), 1e-300);
    if (bgnl) {  // the background's own load, N(0) = int [H(B_bg) - nu_vac B_bg] . curl v over magnetic elements
      mfem::ParGridFunction zero(&fes);
      zero = 0.0;
      mfem::Vector N0;
      flux_form(zero, N0);
      ref = std::max(ref, free_norm(N0));
    }
    if (!(ref > 1e-300)) {
      // A design driven only by its superconducting bodies (fixed fluxoids, prescribed net currents): no load and no
      // background. The drive enters through the bodies' values on the essential DOFs; the reference is the load those
      // values put on the free DOFs through the linear operator, |K u_e| there (u_e: u on the essential DOFs at the
      // stage's start, zero elsewhere), the counterpart of |b| for a winding: a converged linear solve has
      // |K_ff u_f| = |K_fe u_e|.
      mfem::Vector U(nt), Ue(nt), KU(nt);
      u.GetTrueDofs(U);
      Ue = 0.0;
      for (int i : ess) Ue(i) = U(i);
      Kfull->Mult(Ue, KU);
      ref = std::max(free_norm(KU), 1e-300);
    }
    const double tol = 1e-9, res_tol = 1e-10;
    // update size in the curl-curl energy norm: insensitive to gauge (gradient) components, which the
    // eps-regularized solves amplify from round-off without changing B
    auto energy_norm = [&](const mfem::ParGridFunction& x) {
      mfem::Vector X(nt), KX(nt);
      x.GetTrueDofs(X);
      Kfull->Mult(X, KX);
      return std::sqrt(std::max(gdot(X, KX), 0.0));
    };
    // the merit's law terms w(B_tot) - w(B_bg) cancel to the reaction's share: their own size, int w(|B_bg|) over the
    // law's elements, enters the round-off of the merit (a weakly magnetic law in a strong background has a reaction
    // far below it)
    double wbg = 0;
    if (bgnl) {
      mfem::Vector x(3);
      for (int e = 0; e < ne; ++e) {
        const BHLaw* law = P.elem_bh[e];
        if (!law || in_shell(e)) continue;
        mfem::ElementTransformation* T = pm.GetElementTransformation(e);
        for (int q = 0; q < irq.GetNPoints(); ++q) {
          T->SetIntPoint(&irq.IntPoint(q));
          double bb[3];
          background_at(P, *T, irq.IntPoint(q), bb);
          wbg += irq.IntPoint(q).weight * T->Weight() * law->energy(magnetic::norm3(bb));
        }
      }
      wbg = allsum(wbg);
    }
    mfem::Vector Rt;
    double rel_step = 1, res = 0, collapse_slope = 0, last_step = 1;
    int it = 0;
    bool converged = false, collapsed = false;
    newton::Reason reason = newton::Reason::iteration_cap;
    json history = json::array(), check;
    const double merit_sign = fault.merit_sign() ? -1.0 : 1.0;
    // The options of the step solves (nlin; without them every step is solved as any other solve). Per stage: the
    // forcing sequence starts at eta0 and the first step builds a hierarchy. Every decision below is taken on global
    // quantities (norms reduced over the ranks, Krylov counts): every rank decides alike.
    const bool lin_on = nlin.record;
    const bool inexact = nlin.inexact && !fixed_steps;
    const bool secant_pc = nlin.secant;
    const newton::Forcing forcing = newton_forcing();
    // a step solve whose true relative residual |K d + F| / |F| is above this is solved again tenfold tighter: the
    // forcing term bounds the Krylov method's own (preconditioned) residual, which measured up to 17 times below the
    // true one; the search's residual test and Kelley's floor need a true reduction below 1 (at the cap 1e-2 the largest
    // measured is 0.09)
    constexpr double kTrueResidualBound = 0.3;
    // iterations below which a solve gives the lagging rule no rate (CG's start-up): the reference and the last count
    // are at least this (a 2-iteration solve to 1e-2 measured 1 iteration per decade, refusing hierarchies that a fresh
    // one did not beat)
    constexpr int kLagMinCount = 10;
    mfem::ParGridFunction last_du(&fes);  // the last accepted step, t du
    bool have_last_du = false;
    newton::LagState lag;
    // a hierarchy kept by the lagging rule that failed (did not reach its tolerance within the budget): the iron's
    // tangent moves faster than a hierarchy lasts, so the rest of the stage builds one for every step (measured: after
    // such a failure each later reuse ran into the 800-iteration cap and doubled the stage's cost)
    bool lag_off = false;
    double res_prev = std::numeric_limits<double>::quiet_NaN(), eta_prev = res_prev;
    SolveCall step_call;
    step_call.krylov = nlin.krylov;
    step_call.timed_setup = lin_on;
    const Timer stage_timer;
    // the operator AMS is built on with "secant": the isotropic secant reluctivity nu(|B_tot|) I at u (the linear
    // reluctivity elsewhere, the shell's mapped tensor), plus the same gauge mass
    auto assemble_secant = [&]() {
      const double ta = timer.seconds();
      NuTensorCoefficient sec(&u, P.elem_bh, nu_attr, true, shell, bgp);
      mfem::ParBilinearForm as(&fes);
      auto* cs = new mfem::CurlCurlIntegrator(sec);
      cs->SetIntRule(&irq);
      as.AddDomainIntegrator(cs);
      as.AddDomainIntegrator(new mfem::VectorFEMassIntegrator(eps));
      as.Assemble();
      if (!P.operator_terms.empty())
        for (auto& t : P.operator_terms)
          if (t.add_operator) t.add_operator(as.SpMat(), OperatorTerms::preconditioner);
      as.Finalize();
      pc_matrix.reset(as.ParallelAssemble());
      lin_tot.assembly_s += timer.seconds() - ta;
      ++lin_tot.operator_assemblies;
    };
    auto account = [&](bool lift) {  // a Newton-stage solve's cost: every hierarchy built for it counts
      lin_tot.krylov_iterations += last_solve.iterations;
      if (lift) lin_tot.lift_krylov_iterations += last_solve.iterations;
      lin_tot.ams_setup_s += last_solve.setup_s;
      lin_tot.krylov_s += last_solve.krylov_s;
      lin_tot.assembly_s += last_solve.assembly_s;
      if (last_solve.built) ++lin_tot.ams_setups;
      // with "secant" every hierarchy of a step is built on the secant operator (assembled before the solve that builds)
      AXMP_REQUIRE(!secant_pc || !last_solve.built || last_solve.built_on_given,
                   "internal: an AMS hierarchy of a Newton step was built on the tangent under preconditioner "
                   "\"secant\"", "/solver/static/linear/preconditioner", "Report this as a bug.");
    };
    for (; it < max_newton; ++it) {
      residual(u, Rt);
      res = free_norm(Rt) / ref;
      if (fault.nonfinite_at(stage_index, it)) res = std::numeric_limits<double>::quiet_NaN();
      if (!std::isfinite(res)) {  // a law value that is not finite: the stage stops at the last finite iterate
        reason = newton::Reason::law_not_finite;
        break;
      }
      if (it == 0 && stage_index >= 0) {  // diagnostics: field and reluctivity contrast in the iron
        double bmax = 0, rmax = 1;
        int nfe = 0;
        mfem::Vector Bq(3);
        for (int e = 0; e < ne; ++e) {
          const BHLaw* law = P.elem_bh[e];
          if (!law) continue;
          ++nfe;
          mfem::ElementTransformation* T = pm.GetElementTransformation(e);
          for (int q = 0; q < irq.GetNPoints(); ++q) {
            T->SetIntPoint(&irq.IntPoint(q));
            u.GetCurl(*T, Bq);
            if (bgnl) {  // the total field
              double bg[3];
              background_at(P, *T, irq.IntPoint(q), bg);
              for (int k = 0; k < 3; ++k) Bq(k) += bg[k];
            }
            const double bb = Bq.Norml2();
            bmax = std::max(bmax, bb);
            rmax = std::max(rmax, law->nu(bb) / law->nu0());
          }
        }
        bmax = allmax(bmax);
        rmax = allmax(rmax);
        log(2, strcat("  iron: ", static_cast<long>(allsum(nfe)), " elements, initial max |B| ", bmax, " T, max nu/nu0 ", rmax));
      }
      if (rtol > 0 ? ((it == 0 ? !first_step : last_step >= 0.25) && res <= rtol)
                   : (res < res_tol && !(first_step && it == 0))) {
        converged = true;
        break;
      }
      // the step's tolerance (the forcing term; the fixed tolerance otherwise) and its hierarchy (built for this step,
      // or kept under lagging)
      const double eta = inexact ? newton::forcing_term(forcing, it, res, res_prev, eta_prev, rtol > 0 ? rtol : res_tol)
                                 : so.tol;
      bool build = !lin_on || lag_off || newton::must_rebuild(lag, nlin.lagging);
      std::string pc_state = build ? "built" : "reused";
      NuTensorCoefficient tangent(&u, P.elem_bh, nu_attr, false, shell, bgp);
      set_nu_mat(&tangent, OperatorTerms::tangent);
      const double t_asm = timer.seconds();
      mfem::ParBilinearForm ad(&fes);
      auto* cc = new mfem::CurlCurlIntegrator(tangent);
      cc->SetIntRule(&irq);
      ad.AddDomainIntegrator(cc);
      ad.AddDomainIntegrator(new mfem::VectorFEMassIntegrator(eps));
      ad.Assemble();
      if (!P.operator_terms.empty())
        for (auto& t : P.operator_terms)
          if (t.add_operator) t.add_operator(ad.SpMat(), OperatorTerms::tangent);
      ad.Finalize();
      std::unique_ptr<mfem::HypreParMatrix> Kd(ad.ParallelAssemble());
      if (lin_on) {
        lin_tot.assembly_s += timer.seconds() - t_asm;
        ++lin_tot.operator_assemblies;
      }
      // the tangent is the operator of this epoch: handed to the solve cache instead of being assembled there again;
      // with free masters an unmodified copy stays here for the masters' Schur complement (the cache eliminates its own)
      handed_op = nf > 0 ? std::make_unique<mfem::HypreParMatrix>(*Kd) : std::move(Kd);
      handed_epoch = op_epoch;
      if (lin_on && build && secant_pc) assemble_secant();
      pc_keep = lin_on && !build;
      SolveCall call = step_call;
      call.tol = eta;
      mfem::ParGridFunction du(&fes);
      du = 0.0;
      mfem::Vector rhs(Rt);
      rhs.Neg();
      int step_its = 0, retries = 0;
      // A step solve on a kept hierarchy that fails is repeated once on a hierarchy built for this operator; its
      // failure is reported by the repeat. Its iterations are capped at the lagging rule's budget: a solve that needs
      // more iterations per decade than `lagging` times those of the step that built the hierarchy would have the next
      // step rebuild it anyway, so it stops there and rebuilds now (measured: a hierarchy kept across the first Newton
      // step, while the iron's saturated set moves, can need more than the 800-iteration cap).
      call.quiet_failure = lin_on && !build;
      if (lin_on && !build)
        call.maxit = static_cast<int>(std::max(1.0, std::floor(nlin.lagging * lag.reference_iterations *
                                                               newton::decades(eta) / lag.reference_decades)));
      if (inexact && fault.inexact_cap() > 0)  // the test hook: an inexact step solve that fails (its fallback's tests)
        call.maxit = call.maxit > 0 ? std::min(call.maxit, fault.inexact_cap()) : fault.inexact_cap();
      solve(ess, du, rhs, nullptr, &call);
      call.quiet_failure = false;
      call.maxit = 0;
      if (lin_on) account(false);
      step_its += last_solve.iterations;
      // the count the lagging rule takes for this step: its solve on the step's hierarchy at the forcing term (a
      // failed try on a kept hierarchy, a repeat and retries excluded), at least kLagMinCount
      int lag_count = std::max(kLagMinCount, last_solve.iterations);
      if (lin_on && !build && (!last_solve_ok || fault.lagged_solve_at(stage_index, it))) {
        ++lin_tot.lagged_failures;
        lag_off = true;
        pc_state = "rebuilt_after_failure";
        build = true;
        if (secant_pc) assemble_secant();
        pc_rebuild = true;
        du = 0.0;
        solve(ess, du, rhs, nullptr, &call);
        account(false);
        step_its += last_solve.iterations;
        lag_count = std::max(kLagMinCount, last_solve.iterations);
      }
      int res_retries = 0;
      // the true linear residual below kTrueResidualBound (inexact steps only), solving again tenfold tighter
      auto bound_true_residual = [&]() {
        while (inexact && last_solve_ok && last_solve.relative_residual > kTrueResidualBound && call.tol > so.tol) {
          ++res_retries;
          ++lin_tot.residual_retries;
          call.tol = std::max(so.tol, call.tol * 0.1);
          du = 0.0;
          solve(ess, du, rhs, nullptr, &call);
          account(false);
          step_its += last_solve.iterations;
        }
      };
      bound_true_residual();
      double tol_used = call.tol, lin_res = last_solve.relative_residual;
      bool solved = last_solve_ok && !fault.linear_solve_at(stage_index, it);
      if (lin_on && fault.ascent_at(stage_index, it)) du.Neg();
      // the free masters' lifts: solved at the fixed tolerance whatever the forcing term (they enter the masters'
      // Schur complement), with the step's hierarchy and Krylov method
      std::vector<double> beta(nf, 0.0);
      std::vector<std::unique_ptr<mfem::ParGridFunction>> dk(nf);
      Eigen::MatrixXd Rm(nf, nf);
      json lift_record = json::array();
      if (nf > 0) {
        mfem::Vector zero(nt), KD(nt), D(nt);
        zero = 0.0;
        SolveCall lift_call = step_call;
        for (int k = 0; k < nf; ++k) {
          dk[k] = std::make_unique<mfem::ParGridFunction>(&fes);
          *dk[k] = bodies[free[k].first].lifts[free[k].second];
          solve(ess, *dk[k], zero, nullptr, lin_on ? &lift_call : nullptr);
          solved = solved && last_solve_ok;
          if (lin_on) {
            account(true);
            lift_record.push_back({{"tolerance", last_solve.tolerance}, {"krylov_iterations", last_solve.iterations},
                                   {"relative_residual", last_solve.relative_residual}});
          }
        }
        for (int k = 0; k < nf; ++k) {
          dk[k]->GetTrueDofs(D);
          Kd->Mult(D, KD);
          for (int j = 0; j < nf; ++j) Rm(j, k) = gdot(H[j], KD);
        }
      }
      // the direction from a step solve: with the masters' increments (the constraints of the linearization), and
      // without its gradient part
      auto direction = [&]() {
        if (nf > 0) {
          mfem::Vector D(nt), T0(nt);
          du.GetTrueDofs(D);
          Kd->Mult(D, T0);
          T0 += Rt;
          Eigen::VectorXd rv(nf);
          for (int j = 0; j < nf; ++j) rv(j) = target[j] - gdot(H[j], T0);
          Eigen::VectorXd bt = Rm.fullPivLu().solve(rv);
          for (int k = 0; k < nf; ++k) {
            beta[k] = bt(k);
            du.Add(bt(k), *dk[k]);
          }
        }
        // The step's gradient part changes no field: it lies in the near-null space of the curl-curl operator, which
        // only the gauge mass fixes, and the solve (on a right-hand side cleaned of gradients, to a relative tolerance)
        // leaves it arbitrary. The merit's gauge-mass and load terms see it, and near convergence that noise exceeds the
        // merit's true change along the step (measured: a slope of +0.03 J against an expected -1e-6 J, which no Armijo
        // trial survives). Removed: du minus its projection onto the gradients of the H1 functions that vanish on the
        // essential set, in the inner product of `clean` (so that the residual's part that `clean` removes is orthogonal
        // to the step). The cleaned residual after the step, and every field, are unchanged. It is the adjoint of the
        // cleaning: the bodies' harmonic gradients first (its second part), then the gradients vanishing on the
        // essential set, the latter from the step's free entries only, as the cleaning zeroes essential entries before
        // G^T. With free masters (a body with a prescribed net current) the step carries the lifts on essential DOFs:
        // taken into the mass product, they made the projection the cleaning's adjoint only up to the mass coupling
        // of those entries, and the computed slope then differed from the model's (PCG's d.Kd) by terms of the size of
        // the removed gradients' (measured near convergence with a superconducting body next to saturated iron: +6.4e-9
        // J against the model's -6.7e-9 J, at every tolerance down to 1e-11; from the free entries, -6.7e-9 J). The
        // slope is computed after the projection: the exact derivative along the projected step.
        {
          mfem::Vector D(nt), MD(nt), c(h1.GetTrueVSize()), phi(h1.GetTrueVSize()), g(nt);
          du.GetTrueDofs(D);
          if (clean_cache.nbody > 0) {
            const int nb = clean_cache.nbody;
            Eigen::MatrixXd Gt(nb, nb);
            Eigen::VectorXd r(nb);
            for (int j = 0; j < nb; ++j)
              for (int k = 0; k < nb; ++k) Gt(k, j) = gdot(clean_cache.gk[j], clean_cache.Mg[k]);
            for (int k = 0; k < nb; ++k) r(k) = gdot(clean_cache.Mg[k], D);
            const Eigen::VectorXd bc = Gt.fullPivLu().solve(r);
            mfem::Vector corr(nt);
            corr = 0.0;
            for (int j = 0; j < nb; ++j) corr.Add(bc(j), clean_cache.gk[j]);
            for (int i : ess) corr(i) = 0.0;
            D -= corr;
          }
          {
            mfem::Vector Df(D);
            for (int i : ess) Df(i) = 0.0;
            Mnd->Mult(Df, MD);
          }
          G->MultTranspose(MD, c);
          for (int i : clean_cache.ess_h1) c(i) = 0.0;
          phi = 0.0;
          clean_cache.pcg->Mult(c, phi);
          G->Mult(phi, g);
          D -= g;
          du.SetFromTrueDofs(D);
        }
        // the slope of Pi along the step: the full residual against the step's true DOFs (body DOFs included, which
        // carry the free masters' lifts), less the masters' targets times their increments
        mfem::Vector D(nt);
        du.GetTrueDofs(D);
        double sl = gdot(Rt, D);
        for (int k = 0; k < nf; ++k) sl -= target[k] * beta[k];
        return sl;
      };
      double slope = 0;
      if (solved) {
        slope = direction();
        // the descent check of an inexact step: a direction whose computed slope is not negative is solved again from
        // zero, a hundredfold tighter, down to the fixed tolerance; at the fixed tolerance it goes to the line search,
        // which refuses it. (PCG from zero gives b.d = d.Kd > 0 for its own eliminated, cleaned system; the slope after
        // the gradient projection is that value up to the projection's H1 solves and, with free masters, the masters'
        // increments; FGMRES has no such property.)
        while (inexact) {
          const newton::DescentDecision dd = newton::check_descent(slope, tol_used, so.tol);
          if (dd.action != newton::Descent::tighten) break;
          ++retries;
          ++lin_tot.descent_retries;
          tol_used = dd.tolerance;
          call.tol = tol_used;
          du = 0.0;
          solve(ess, du, rhs, nullptr, &call);
          account(false);
          step_its += last_solve.iterations;
          bound_true_residual();
          tol_used = call.tol;
          lin_res = last_solve.relative_residual;
          if (!last_solve_ok) {
            solved = false;
            break;
          }
          slope = direction();
        }
      }
      if (lin_on) newton::record_step(lag, build, lag_count, newton::decades(eta));
      pc_keep = false;  // the step's solves (the first, a repeat, the lifts, retries) are done
      set_nu_mat(nullptr);
      if (!solved) {  // the iterate is kept
        // a tangent that is not finite at a finite residual is the law's value, not a failure of the linear solver
        reason = last_solve_not_finite ? newton::Reason::law_not_finite : newton::Reason::linear_solve_failed;
        break;
      }
      // line search on Pi
      const double Pi0 = merit_sign * functional(u, alpha);
      if (!std::isfinite(Pi0)) {
        reason = newton::Reason::law_not_finite;
        break;
      }
      double t = 1.0;
      mfem::ParGridFunction ut(&fes);
      std::vector<double> at(nf);
      json entry = {{"iter", it}, {"relative_residual", res}, {"merit_J", Pi0}, {"slope_J", slope}};
      const double t_ls = timer.seconds();
      {
        // Armijo: never a step that raises the merit beyond round-off. The round-off scale is the sum of the
        // magnitudes of the merit's terms (the two law terms that cancel each counted with their size), so that a
        // merit near zero by cancellation still has one.
        double roundoff = 0;
        {
          mfem::Vector U(nt), MU(nt);
          u.GetTrueDofs(U);
          Meps->Mult(U, MU);
          roundoff = 1e-12 * (std::fabs(Pi0) + std::fabs(gdot(Braw, U)) + 0.5 * std::fabs(gdot(U, MU)) +
                              std::fabs(energy(u, 4)) + 2.0 * wbg);
        }
        auto trial = [&](double tt) {
          ut = u;
          ut.Add(tt, du);
          for (int k = 0; k < nf; ++k) at[k] = alpha[k] + tt * beta[k];
        };
        const newton::LineSearchResult ls = newton::armijo(
            Pi0, slope, res, roundoff,
            [&](double tt) {
              trial(tt);
              return merit_sign * functional(ut, at);
            },
            [&](double tt) {
              trial(tt);
              mfem::Vector Rtt;
              residual(ut, Rtt);
              return free_norm(Rtt) / ref;
            });
        t = fault.collapse_at(stage_index, it) ? 0.0 : ls.step;
        if (t > 0) {
          u.Add(t, du);
          for (int k = 0; k < nf; ++k) alpha[k] += t * beta[k];
          last_du = du;
          last_du *= t;
          have_last_du = true;
        } else {
          collapsed = true;
          collapse_slope = slope;
          // on a convex merit with a consistent residual a collapse is an inconsistency: check the merit's
          // derivative along the step against the residual's slope
          const newton::DirectionalCheck dc = newton::directional_check(
              slope,
              [&](double tt) {
                trial(tt);
                return merit_sign * functional(ut, at);
              },
              roundoff);
          check = {{"slope", dc.slope}, {"finite_difference_slope", dc.fd_slope},
                   {"relative_difference", dc.relative_difference}, {"step", dc.step}, {"passed", dc.passed},
                   {"conclusive", dc.conclusive}, {"roundoff", dc.roundoff}, {"units", "J"}};
        }
        entry["step"] = t;
        entry["halvings"] = ls.halvings;
        entry["accepted_by"] = t > 0 ? newton::name(ls.accepted_by) : "none";
        entry["merit_after_J"] = ls.merit;
        entry["roundoff_J"] = roundoff;
      }
      rel_step = t * energy_norm(du) / std::max(energy_norm(u), 1e-300);
      entry["update"] = rel_step;
      if (lin_on) {
        lin_tot.line_search_s += timer.seconds() - t_ls;
        entry["forcing_term"] = eta;
        entry["linear_tolerance"] = tol_used;
        entry["krylov_iterations"] = step_its;
        entry["linear_relative_residual"] = lin_res;
        entry["descent_retries"] = retries;
        entry["residual_retries"] = res_retries;
        entry["preconditioner"] = pc_state;
        if (nlin.lagging > 0) entry["lagging_count"] = lag_count;
        entry["lift_solves"] = lift_record;
      }
      res_prev = res;
      eta_prev = eta;
      history.push_back(entry);
      log(2, strcat("  newton ", it, ": residual ", res, ", step ", t, ", |du|_K/|u|_K ", rel_step));
      last_step = t;
      if (collapsed) {
        ++it;
        reason = newton::Reason::line_search_collapsed;
        break;
      }
      // the step-norm test: not with inexact solves (a loose step is short because it is loose, not because the
      // iterate converged); the residual test alone then stops the stage
      if (rtol <= 0 && !inexact && rel_step < tol && t >= 0.25) {
        converged = true;
        ++it;
        break;
      }
    }
    if (converged) reason = newton::Reason::converged;
    residual(u, Rt);
    res = free_norm(Rt) / ref;
    // a collapsed line search at the residual's floor: the kept iterate meets the stopping test (made before each
    // step, so this is the first iteration of a stage whose first step is forced, as a gauge-refresh stage's is)
    if (collapsed && std::isfinite(res) && (rtol > 0 ? res <= rtol : res < res_tol)) {
      converged = true;
      reason = newton::Reason::converged;
    }
    log(1, strcat("  nonlinear iron: ", it, " Newton iterations, relative residual ", res));
    // The last accepted step's largest relative change of B in the law's elements, |t curl du| / |B_tot| at their
    // quadrature points (|B_tot| floored at 1e-6 of its largest value there): after a superlinear iteration the
    // distance of the iterate before the step to the solution, so a bound on the final iterate's (the stopping test
    // on the residual bounds the field in unsaturated iron only to about mu_r times the residual).
    if (have_last_du && lin_on) {
      double bmax = 0, cmax = 0;
      std::vector<double> bq, cq;
      mfem::Vector Bq(3), Cq(3);
      for (int e = 0; e < ne; ++e) {
        if (!P.elem_bh[e] || in_shell(e)) continue;
        mfem::ElementTransformation* T = pm.GetElementTransformation(e);
        for (int q = 0; q < irq.GetNPoints(); ++q) {
          T->SetIntPoint(&irq.IntPoint(q));
          u.GetCurl(*T, Bq);
          add_bg(*T, Bq);
          last_du.GetCurl(*T, Cq);
          bq.push_back(Bq.Norml2());
          cq.push_back(Cq.Norml2());
          bmax = std::max(bmax, bq.back());
        }
      }
      bmax = allmax(bmax);
      for (size_t k = 0; k < bq.size(); ++k) cmax = std::max(cmax, cq[k] / std::max(bq[k], 1e-6 * bmax));
      out.last_field_change = bmax > 0 ? allmax(cmax) : 0.0;
    }
    out.reason = reason;
    out.converged = converged;
    out.collapsed = collapsed;
    out.iterations = it;
    out.res = res;
    out.rel_step = rel_step;
    out.collapse_slope = collapse_slope;
    out.history = std::move(history);
    out.check = std::move(check);
    out.merit = functional(u, alpha);
    // reactions from the nonlinear residual
    for (size_t bi = 0; bi < bodies.size(); ++bi)
      for (size_t j = 0; j < bodies[bi].lifts.size(); ++j) {
        mfem::ParGridFunction hg(&fes);
        hg = bodies[bi].lifts[j];
        mfem::Vector Hj(nt);
        hg.GetTrueDofs(Hj);
        auto& g = jbodies[bi]["generators"][j];
        g["net_current_A"] = gdot(Hj, Rt);
        for (int k = 0; k < nf; ++k)
          if (free[k].first == static_cast<int>(bi) && free[k].second == static_cast<int>(j)) g["fluxoid_coefficient"] = alpha[k];
      }
    if (lin_on) lin_tot.newton_s += stage_timer.seconds();
    return out;
  };
  // A Newton stage. Under inexact steps a result that does not converge (for any reason but a law value that is not
  // finite) is not reported before the same work has been done with fixed-tolerance steps: inexact steps may cost
  // time but cannot turn a solve that converges with exact steps into one that does not, since the rerun is the exact
  // iteration itself (from the kept iterate there would be no such guarantee; measured, before the projection's
  // repair: with a superconducting body next to saturated iron the kept iterate's direction was uphill at every
  // tolerance). The drive's stages (stage_index >= 0) are handled by the stage driver as a whole, so that a capped
  // stage is still extended or continued with inexact steps first (`fixed_all` then makes every stage of the rerun
  // exact); a gauge-refresh stage (stage_index < 0), which no driver continues, is run again here from its start.
  bool fixed_all = false;
  auto newton_static = [&](const std::vector<Body>& bodies, const std::vector<int>& body_of,
                           const std::vector<std::vector<MasterSpec>>& spec_of, const mfem::Vector& Bsrc,
                           mfem::ParGridFunction& u, json& jbodies, int stage_index, int max_newton, double rtol,
                           bool first_step) -> StageResult {
    if (!nlin.inexact || fixed_all || stage_index >= 0 || max_newton <= 0)
      return newton_attempt(bodies, body_of, spec_of, Bsrc, u, jbodies, stage_index, max_newton, rtol, first_step,
                            fixed_all);
    const mfem::ParGridFunction u0(u);
    const json jb0 = jbodies;
    StageResult r = newton_attempt(bodies, body_of, spec_of, Bsrc, u, jbodies, stage_index, max_newton, rtol, first_step,
                                   false);
    if (r.converged || r.reason == newton::Reason::law_not_finite) return r;
    log(1, strcat("  inexact Newton stage ended ", newton::name(r.reason), " after ", r.iterations,
                  " iterations: the stage again from its start with fixed-tolerance steps"));
    ++lin_tot.fallback_stages;
    lin_tot.fallback_discarded_steps += r.iterations;
    u = u0;
    jbodies = jb0;
    StageResult f = newton_attempt(bodies, body_of, spec_of, Bsrc, u, jbodies, stage_index, max_newton, rtol, first_step,
                                   true);
    f.fallback = true;
    f.fallback_reason = r.reason;
    f.fallback_after = r.iterations;
    return f;
  };
  // the record of the static nonlinear solve (filled by the stage driver at the static solve)
  bool newton_record = false, newton_continuation_given = false;
  double newton_state_factor = 1.0;  // the drive factor of the written state
  std::string newton_guess;
  newton::ContinuationResult newton_result;
  StageResult newton_last;
  json stage_records = json::array();
  json newton_fallback;  // the solve-level fallback to fixed-tolerance steps (null: none)
  int newton_refresh_max = 0, refresh_iterations = 0;
  json refresh_stages = json::array(), refresh_estimate;  // null: no estimate
  std::string refresh_started_by;                         // why the stages ran (empty: none ran)
  bool refresh_unresolved = false;  // a stage's shift was below what the linear solves resolve (nothing measured)
  std::unique_ptr<mfem::ParGridFunction> refresh_change;  // the last converged refresh stage's change of u
  const double kRefreshTarget = 1e-7;  // designs without a background: the stop on a stage's B_change
  const double kGaugeWarn = 1e-6;      // the static.gauge_bias threshold, and the stop on the estimate of the bias left
  const int kAutoRefreshStages = 3;    // the automatic refresh's cap

  // ---- the proximal gauge refresh: after the drive's final stage converged at u_k, a stage whose functional has
  // eps/2 |u - u_k|^2 in place of eps/2 |u|^2 (the right-hand side shifted by M_eps u_k; operator, tangent and AMS
  // setup unchanged), warm-started at u_k, with the same stopping test (made after one step: the stage starts at a
  // residual of the size of the bias) and cap. Iterated Tikhonov regularization: a stage multiplies the bias by about
  // the bias itself (its source is M_eps times the previous bias, not M_eps u). Each stage reports B_change =
  // |curl(u - u_k)| / |B_tot(u)| (L2 over every element outside the mapped shell: the bias it removed, as seen
  // globally) and the norm of u's gradient part (the L2 projection of u onto the gradients of H1 of the same order,
  // against |u|: a load with a small incompatible part adds the same pure gradient at every stage). A design with a
  // background and a law measures the bias that remains after each stage with the one-solve estimate of the checks
  // below (its shielded patches see a cavity that B_change cannot) and stops when it is at most kGaugeWarn; a design
  // without one measures it after each stage with the same one-solve estimate, per region and per patch (see
  // refresh_stage), and stops when it is below kRefreshTarget. Either stops after
  // `newton_refresh_max` stages, or at a stage that does not converge (which restores u_k and ends the refresh).
  std::unique_ptr<mfem::HypreParMatrix> gp_L, gp_Le;
  std::unique_ptr<mfem::HypreBoomerAMG> gp_amg;
  std::unique_ptr<mfem::HyprePCG> gp_pcg;
  mfem::Array<int> gp_ess;
  auto gradient_part_norm = [&](const mfem::ParGridFunction& x) {
    if (!gp_L) {
      h1.GetEssentialTrueDofs(bdr, gp_ess);
      gp_L.reset(mfem::RAP(Mnd.get(), G.get()));
      ensure_diagonal(gp_L, gp_ess);
      gp_Le.reset(gp_L->EliminateRowsCols(gp_ess));
      gp_amg = std::make_unique<mfem::HypreBoomerAMG>(*gp_L);
      gp_amg->SetPrintLevel(0);
      gp_pcg = std::make_unique<mfem::HyprePCG>(*gp_L);
      gp_pcg->SetTol(1e-12);
      gp_pcg->SetMaxIter(500);
      gp_pcg->SetPrintLevel(0);
      gp_pcg->SetPreconditioner(*gp_amg);
    }
    mfem::Vector X(fes.GetTrueVSize()), MX(fes.GetTrueVSize()), c(h1.GetTrueVSize()), phi(h1.GetTrueVSize());
    x.GetTrueDofs(X);
    Mnd->Mult(X, MX);
    G->MultTranspose(MX, c);
    for (int i : gp_ess) c(i) = 0.0;
    phi = 0.0;
    gp_pcg->Mult(c, phi);
    mfem::Vector g(fes.GetTrueVSize()), Mg(fes.GetTrueVSize());
    G->Mult(phi, g);
    Mnd->Mult(g, Mg);
    const double num = gdot(g, Mg), den = gdot(X, MX);
    return den > 0 ? std::min(1.0, std::sqrt(std::max(num, 0.0) / den)) : 0.0;
  };
  // one refresh stage; true when it converged and changed u (refresh_change is then u_k - u_(k-1))
  auto refresh_stage = [&](const std::vector<Body>& bodies, const std::vector<std::vector<MasterSpec>>& ms,
                           const mfem::Vector& b_drive, json& jb, int max_newton, double rtol) {
    const int nt = fes.GetTrueVSize();
    Timer stage_timer;
    mfem::ParGridFunction u_prev(*P.A_lab);
    const json jb_prev = jb;
    mfem::Vector Up(nt), MUp(nt);
    u_prev.GetTrueDofs(Up);
    Meps->Mult(Up, MUp);
    mfem::Vector Bs(b_drive);
    Bs += MUp;
    const StageResult r = newton_static(bodies, P.body_static, ms, Bs, *P.A_lab, jb, -1, max_newton, rtol, true);
    refresh_iterations += r.iterations;
    json st = {{"newton_iterations", r.iterations}, {"relative_residual", r.res}};
    if (r.fallback)
      st["fallback_to_fixed"] = {{"after_iterations", r.fallback_after}, {"reason", newton::name(r.fallback_reason)}};
    if (r.reason == newton::Reason::linear_solve_failed && r.iterations == 0 && r.res < 1e-10) {
      // the stage starts converged (its proximal shift is below the Newton tolerance) and its first solve, on a
      // right-hand side at round-off, does not meet its bound: the shift is below what the solves resolve, so the
      // stage changes nothing, nothing is measured, and the refresh ends (measured: an iron design without a
      // background at the default kappa, relative residual 4.9e-12)
      *P.A_lab = u_prev;
      jb = jb_prev;
      st["B_change"] = nullptr;
      st["reason"] = newton::name(r.reason);
      st["note"] = "the stage started converged: its shift is below what the linear solves resolve; u is unchanged";
      st["gradient_part_norm"] = gradient_part_norm(*P.A_lab);
      st["seconds"] = allmax(stage_timer.seconds());
      refresh_stages.push_back(st);
      refresh_estimate = nullptr;
      refresh_unresolved = true;
      return false;
    }
    if (!r.converged) {
      *P.A_lab = u_prev;
      jb = jb_prev;
      st["B_change"] = nullptr;
      st["reason"] = newton::name(r.reason);
      st["seconds"] = allmax(stage_timer.seconds());
      refresh_stages.push_back(st);
      refresh_estimate = nullptr;
      return false;
    }
    // B_change over every element outside the mapped shell
    double dB2 = 0, B2 = 0;
    {
      mfem::ParGridFunction du(*P.A_lab);
      du -= u_prev;
      mfem::Vector c(3), cb(3);
      for (int e = 0; e < ne; ++e) {
        if (in_shell(e)) continue;
        mfem::ElementTransformation* T = pm.GetElementTransformation(e);
        for (int q = 0; q < irq.GetNPoints(); ++q) {
          T->SetIntPoint(&irq.IntPoint(q));
          const double w = irq.IntPoint(q).weight * T->Weight();
          du.GetCurl(*T, c);
          P.A_lab->GetCurl(*T, cb);
          add_bg(*T, cb);
          dB2 += w * (c * c);
          B2 += w * (cb * cb);
        }
      }
      dB2 = allsum(dB2);
      B2 = allsum(B2);
    }
    const double change = B2 > 0 ? std::sqrt(dB2 / B2) : 0.0;
    refresh_change = std::make_unique<mfem::ParGridFunction>(*P.A_lab);
    *refresh_change -= u_prev;
    st["B_change"] = change;
    double measure = change;
    if (!bgnl) {
      // The bias that remains, per region and per patch, as a design with a background measures it after each stage
      // (the checks' one-solve estimate): K_T du = -M_eps (u_k - u_(k-1)) with the tangent at u_k and every body
      // pinned, |curl du| / |B_tot| over each region and over each patch (an element and its face neighbours of its
      // region, outside the shell and the superconductors). A bias confined to a shielded volume is invisible in the
      // change over the domain (B_change: a cavity's share of |B|^2 is tiny) but not in its patches. Patches whose
      // RMS |B_tot| is below kPatchFloor of the RMS over all of them (a null of the field) are left out. The estimate
      // is linear in its source, so the stages' own convergence error does not enter it.
      constexpr double kPatchFloor = 1e-6;
      Timer estimate_timer;
      mfem::ParGridFunction dz(&fes);
      dz = 0.0;
      json est_solve;
      {
        mfem::Array<int> ess;
        essential(P.body_static, ess);
        cur_body_of = &P.body_static;
        NuTensorCoefficient tangent(P.A_lab.get(), P.elem_bh, nu_attr, false, shell, bgp);
        set_nu_mat(&tangent, OperatorTerms::tangent);
        mfem::Vector U(nt), MU(nt);
        refresh_change->GetTrueDofs(U);
        Meps->Mult(U, MU);
        MU.Neg();
        solve(ess, dz, MU, &est_solve);
        set_nu_mat(nullptr);
      }
      std::vector<double> esum(3 * static_cast<size_t>(nser), 0.0);  // |curl du|^2, |B_tot|^2, volume
      {
        mfem::Vector c(3), cb(3);
        for (int e = 0; e < ne; ++e) {
          if (in_shell(e) || is_sc(e)) continue;
          mfem::ElementTransformation* T = pm.GetElementTransformation(e);
          double* sm = &esum[3 * static_cast<size_t>(P.loc2ser[e])];
          for (int q = 0; q < irq.GetNPoints(); ++q) {
            T->SetIntPoint(&irq.IntPoint(q));
            const double w = irq.IntPoint(q).weight * T->Weight();
            dz.GetCurl(*T, c);
            P.A_lab->GetCurl(*T, cb);
            sm[0] += w * (c * c);
            sm[1] += w * (cb * cb);
            sm[2] += w;
          }
        }
      }
      MPI_Allreduce(MPI_IN_PLACE, esum.data(), static_cast<int>(esum.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
      auto S = [&](int s2, int k) { return esum[3 * static_cast<size_t>(s2) + k]; };
      auto counted = [&](int s2) { return !(shell.attr > 0 && P.ser_attr[s2] == shell.attr) && !ser_sc(s2); };
      double vtot = 0, btot = 0;
      std::map<std::string, std::array<double, 2>> by_region;
      for (int s2 = 0; s2 < nser; ++s2) {
        if (!counted(s2)) continue;
        vtot += S(s2, 2);
        btot += S(s2, 1);
        auto& r = by_region[ser_region[s2]];
        r[0] += S(s2, 0);
        r[1] += S(s2, 1);
      }
      const double floor2 = kPatchFloor * kPatchFloor * (vtot > 0 ? btot / vtot : 0.0);
      double emax = 0;
      std::string ereg;
      int eel = -1;
      for (const auto& [reg, r] : by_region) {
        const double v = r[1] > 0 ? std::sqrt(r[0] / r[1]) : 0.0;
        if (v > emax) emax = v, ereg = reg, eel = -1;
      }
      const mfem::Table& nb = P.serial->ElementToElementTable();
      for (int s2 = 0; s2 < nser; ++s2) {
        if (!counted(s2) || !(S(s2, 2) > 0)) continue;
        double d2 = S(s2, 0), t2 = S(s2, 1), v = S(s2, 2);
        const int* row = nb.GetRow(s2);
        for (int jn = 0; jn < nb.RowSize(s2); ++jn) {
          const int n = row[jn];
          if (!counted(n) || ser_region[n] != ser_region[s2]) continue;
          d2 += S(n, 0);
          t2 += S(n, 1);
          v += S(n, 2);
        }
        if (!(t2 > 0) || t2 < floor2 * v) continue;
        const double g = std::sqrt(d2 / t2);
        if (g > emax) emax = g, ereg = ser_region[s2], eel = s2;
      }
      st["estimated_relative_bias"] = emax;
      st["estimate_region"] = ereg.empty() ? json(nullptr) : json(ereg);
      if (eel >= 0) {
        mfem::Vector xc(3);
        P.serial->GetElementCenter(eel, xc);
        st["estimate_location_m"] = {xc(0), xc(1), xc(2)};
      }
      st["estimate_solve"] = est_solve;
      st["estimate_seconds"] = allmax(estimate_timer.seconds());
      measure = emax;
    }
    st["gradient_part_norm"] = gradient_part_norm(*P.A_lab);
    st["seconds"] = allmax(stage_timer.seconds());
    refresh_stages.push_back(st);
    refresh_estimate = measure;
    log(1, strcat("  gauge refresh stage ", refresh_stages.size(), ": ", r.iterations, " Newton iterations, B change ",
                  change, bgnl ? std::string() : strcat(", estimated bias left ", measure)));
    return true;
  };
  // the stages of a design without a background (stopped on the estimate of the bias that remains)
  auto gauge_refresh = [&](const std::vector<Body>& bodies, const std::vector<std::vector<MasterSpec>>& ms,
                           const mfem::Vector& b_drive, json& jb, int max_newton, double rtol) {
    for (int stage = 1; stage <= newton_refresh_max; ++stage)
      if (!refresh_stage(bodies, ms, b_drive, jb, max_newton, rtol) ||
          refresh_estimate.get<double>() < kRefreshTarget)
        break;
  };

  // Saturation statistics of the regions with a law at the final state (B_tot: the background included), per region,
  // reduced over the ranks (the regions listed from the serial mesh, the same on every rank).
  auto law_statistics = [&]() {
    std::vector<std::string> names;
    for (int s2 = 0; s2 < nser; ++s2)
      if (ser_mat[s2]->kind == spec::MaterialKind::Iron &&
          std::find(names.begin(), names.end(), ser_region[s2]) == names.end())
        names.push_back(ser_region[s2]);
    std::map<std::string, newton::LawRegionStats> st;
    for (const auto& n : names) st[n];
    mfem::Vector c(3);
    for (int e = 0; e < ne; ++e) {
      const BHLaw* law = P.elem_bh[e];
      if (!law || in_shell(e) || !st.count(P.elem_region[e])) continue;
      newton::LawRegionStats& rs = st[P.elem_region[e]];
      mfem::ElementTransformation* T = pm.GetElementTransformation(e);
      for (int q = 0; q < irq.GetNPoints(); ++q) {
        T->SetIntPoint(&irq.IntPoint(q));
        P.A_lab->GetCurl(*T, c);
        add_bg(*T, c);
        rs.add(*law, c.Norml2(), irq.IntPoint(q).weight * T->Weight());
      }
    }
    json out = json::object();
    for (const auto& n : names) {
      newton::LawRegionStats& rs = st[n];
      double sums[newton::LawRegionStats::kSums], maxs[newton::LawRegionStats::kMax],
          mins[newton::LawRegionStats::kMin];
      rs.pack(sums, maxs, mins);
      for (double& v : sums) v = allsum(v);
      for (double& v : maxs) v = allmax(v);
      for (double& v : mins) v = -allmax(-v);
      rs.unpack(sums, maxs, mins);
      rs.mu_r_initial = allmax(rs.mu_r_initial);
      if (rs.volume > 0) out[n] = rs.to_json();
    }
    return out;
  };
  // whether H, dH/dB and w of every law are finite at the quadrature points of the written static state, on every rank
  auto law_finite_at_state = [&]() {
    int ok = 1;
    mfem::Vector c(3);
    for (int e = 0; e < ne && ok; ++e) {
      const BHLaw* law = P.elem_bh[e];
      if (!law || in_shell(e)) continue;
      mfem::ElementTransformation* T = pm.GetElementTransformation(e);
      for (int q = 0; q < irq.GetNPoints() && ok; ++q) {
        T->SetIntPoint(&irq.IntPoint(q));
        P.A_lab->GetCurl(*T, c);
        add_bg(*T, c);
        const double b = c.Norml2();
        if (!std::isfinite(law->H(b)) || !std::isfinite(law->dHdB(b)) || !std::isfinite(law->energy(b))) ok = 0;
      }
    }
    int all = ok;
    MPI_Allreduce(&ok, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    return all == 1;
  };
  // static.nonlinear of the final state, and the warnings of a solve that did not converge
  int newton_max = 40;
  // emit: the warnings too (false when the record is rebuilt after a refresh stage of a design with a background)
  auto newton_diagnostics = [&](bool emit = true) {
    const StageResult& r = newton_last;
    const bool converged = newton_result.reason == newton::Reason::converged;
    if (!converged && emit) {
      if (r.collapsed) {
        // the directional-derivative check's verdict (static.nonlinear.directional_derivative_check)
        std::string verdict;
        if (r.check.is_object()) {
          if (!r.check.value("passed", false))
            verdict = strcat(" The merit's derivative along the step differs from the residual's slope beyond its "
                             "round-off (relative difference ", r.check.value("relative_difference", 0.0),
                             "): the law's energy is not consistent with its H.");
          else if (!r.check.value("conclusive", false))
            verdict = " The slope is within the merit's round-off: the solve is at the merit's resolution.";
          else
            verdict = " The merit's derivative along the step agrees with the residual's slope.";
        }
        warnings.push_back(strcat("3D Newton (nonlinear iron) stopped at iteration ", r.iterations - 1,
                                  ": no step along the Newton direction decreases the merit (slope ", r.collapse_slope,
                                  " J); the iterate is kept.", verdict, worst_elements_note(P)));
      }
      else if (r.reason == newton::Reason::iteration_cap)
        warnings.push_back(strcat("3D Newton (nonlinear iron) did not converge in ", newton_max,
                                  " iterations: relative step ", r.rel_step, ", relative residual ", r.res, ".",
                                  worst_elements_note(P)));
    }
    newton_diag = {{"newton_iterations", r.iterations}, {"converged", converged}, {"relative_residual", r.res},
                   {"relative_last_step", r.rel_step}};
    {
      int iron_here = 0;
      for (int e = 0; e < ne && !iron_here; ++e) iron_here = P.elem_bh[e] != nullptr;
      newton_diag["history"] = r.history;
      newton_diag["line_search"] = "armijo";
      newton_diag["ranks_with_iron"] = static_cast<int>(std::lround(allsum(iron_here)));
    }
    if ((bgnl || newton_record) && !converged) newton_diag["reason"] = newton::name(newton_result.reason);
    if (newton_result.continued && converged && emit)
      warnings.push_back(strcat("nonlinear static solve: converged through continuation (", newton_result.steps.size(),
                                " Newton stages: the full drive hit the iteration cap, so the drive was raised in "
                                "steps; static.nonlinear.continuation)"));
    if (!newton_record) return;
    if (const std::string fw = newton::fault_warning(); !fw.empty() && emit) warnings.push_back(fw);
    newton_diag["initial_guess"] = newton_guess;
    newton_diag["state_factor"] = newton_state_factor;
    newton_diag["total_newton_iterations"] = newton_result.iterations + refresh_iterations;
    if (newton_continuation_given || newton_result.continued || newton_result.steps.size() > 1)  // or an extension
      newton_diag["continuation"] = {{"mode", newton_continuation_given && !d.solver.statics.continuation_auto
                                                  ? "factors" : "auto"},
                                     {"started_after", newton_result.continued ? json("iteration_cap") : json(nullptr)},
                                     {"reached_factor", newton_result.reached_factor},
                                     {"newton_iterations", newton_result.iterations},
                                     {"steps", stage_records}};
    if (newton_result.reason == newton::Reason::line_search_collapsed && !r.check.is_null())
      newton_diag["directional_derivative_check"] = r.check;
    // the refresh: a design with a background stops on the estimate of the bias that remains (static.nonlinear.gauge,
    // after each stage), one without on the stage's B_change
    json gr = {{"max_stages", newton_refresh_max}, {"target", bgnl ? kGaugeWarn : kRefreshTarget},
               {"stages", refresh_stages}, {"gauge_bias_estimate", refresh_estimate}};
    if (!refresh_stages.empty()) {
      gr["started_by"] = refresh_started_by;
      gr["measure"] = bgnl ? "the one-solve estimate of the bias that remains after each stage "
                             "(static.nonlinear.gauge.estimated_relative_bias)"
                           : "the one-solve estimate of the bias that remains after each stage, K_T du = -M_eps "
                             "(u_k - u_(k-1)), |curl du| / |B_tot| over each region and each patch (an element and "
                             "its face neighbours of its region): a shielded volume's bias, which the change over the "
                             "domain (B_change) cannot see";
    }
    newton_diag["gauge_refresh"] = gr;
    newton_diag["gauge_bias_estimate"] = refresh_estimate;
    newton_diag["regions"] = law_statistics();
    if (nlin.record) {  // the cost of the Newton stages' linear solves
      const newton::Forcing fo = newton_forcing();
      // times: the mean over the ranks of each rank's own (the ranks meet in every collective; the mean keeps each
      // rank's parts within its whole)
      const double nranks = allsum(1.0);
      auto wall = [&](double x) { return allsum(x) / nranks; };
      newton_diag["linear"] = {
          {"tolerance", nlin.inexact ? "eisenstat_walker" : "fixed"},
          {"tolerance_source", nlin.tolerance_given ? "given" : "default"},
          {"preconditioner", nlin.secant ? "secant" : "tangent"},
          {"krylov", (nlin.krylov >= 0 ? nlin.krylov == 1 : so.fgmres != 0) ? "fgmres" : "pcg"},
          {"lagging", nlin.lagging}, {"eta_max", nlin.eta_max},
          {"forcing", {{"eta0", fo.eta0}, {"eta_max", fo.eta_max}, {"gamma", fo.gamma}, {"alpha", fo.alpha},
                       {"threshold", fo.threshold}, {"eta_min", fo.eta_min}}},
          {"newton_steps", newton_result.iterations + refresh_iterations},
          {"ams_setups", lin_tot.ams_setups}, {"operator_assemblies", lin_tot.operator_assemblies},
          {"krylov_iterations", lin_tot.krylov_iterations}, {"lift_krylov_iterations", lin_tot.lift_krylov_iterations},
          {"descent_retries", lin_tot.descent_retries}, {"residual_retries", lin_tot.residual_retries},
          {"lagged_failures", lin_tot.lagged_failures},
          {"fallback", {{"solve", lin_tot.fallback_solve}, {"stages", lin_tot.fallback_stages},
                        {"discarded_steps", lin_tot.fallback_discarded_steps}}},
          {"guess", {{"krylov_iterations", lin_tot.guess_krylov_iterations}, {"seconds", wall(lin_tot.guess_s)}}},
          {"newton_seconds", wall(lin_tot.newton_s)}, {"ams_setup_seconds", wall(lin_tot.ams_setup_s)},
          {"krylov_seconds", wall(lin_tot.krylov_s)}, {"assembly_seconds", wall(lin_tot.assembly_s)},
          {"line_search_seconds", wall(lin_tot.line_search_s)}};
      newton_diag["last_step_field_change"] =
          std::isfinite(r.last_field_change) ? json(r.last_field_change) : json(nullptr);
      if (!nlin.fixed_because.empty()) newton_diag["linear"]["fixed_because"] = nlin.fixed_because;
      if (!newton_fallback.is_null())  // the inexact run did not converge: the drive's stages ran again, exact
        newton_diag["fallback_to_fixed"] = newton_fallback;
    }
    // designs with a background report the bias that remains through static.nonlinear.gauge (its patches see a shielded
    // volume, which this global change does not); the others through the refresh's own measure
    const bool exhausted = emit && !bgnl && !refresh_stages.empty() && !refresh_unresolved &&
                           (refresh_estimate.is_null() || refresh_estimate.get<double>() >= kRefreshTarget);
    if (exhausted) {
      json details = {{"estimated_relative_bias", refresh_estimate}, {"stages", refresh_stages.size()},
                      {"target", kRefreshTarget}, {"kappa", kappa}};
      add_finding(warning_finding(Error(
          strcat("gauge bias: after ", refresh_stages.size(), " proximal gauge-refresh stage(s) the field still changes ",
                 "by ", refresh_estimate.is_null() ? std::string("an unknown amount (a refresh stage did not converge)")
                                                   : strcat(refresh_estimate.get<double>()),
                 " of the total field per stage (target ", kRefreshTarget,
                 "): the gauge mass's bias is not removed to the target (static.nonlinear.gauge_refresh)"),
          "/solver/static/gauge_refresh",
          "Raise solver.static.gauge_refresh (at most 3), or lower AXMP_GAUGE (kappa) if the solve stays robust "
          "(docs/validation/gauge_bias_3d.md).",
          model::codes::static_gauge_bias, details.dump())));
    }
  };

  auto state_of = [&](const std::vector<std::string>& names) -> const spec::Superconductor* {
    const spec::Superconductor* found = nullptr;
    for (auto& s : d.superconductors) {
      if (std::find(names.begin(), names.end(), s.body) == names.end()) continue;
      if (found && (found->azimuthal.kind != s.azimuthal.kind || found->azimuthal.value != s.azimuthal.value ||
                    found->poloidal.kind != s.poloidal.kind || found->poloidal.value != s.poloidal.value ||
                    found->azimuthal_slit != s.azimuthal_slit))
        throw Error("superconducting parts '" + found->body + "' and '" + s.body + "' touch (one body) but have different states",
                    "/superconductors", "Give touching parts identical states or separate them.");
      found = &s;
    }
    return found;
  };

  // gathered copy of a field on the serial mesh, identical on every rank (face-based and point post-processing):
  // element-wise projection of the local field, shared DOFs averaged over their contributions
  auto gather = [&](const mfem::ParGridFunction& u) { return P.gather(u); };

  lap("setup_s");
  // persistent circuits (3D): per circuit, the assembled unit-current source b_c (so that the flux
  // linkage of a field u is b_c . u), and the circuit currents found in the static solve
  struct Circ3 {
    std::string name;
    double target = 0, current = 0;
    mfem::Vector b;  // true dofs
    std::vector<std::pair<int, std::function<void(const mfem::Vector&, mfem::Vector&)>>> unit_J;  // (attr, J at x)
  };
  std::vector<Circ3> circs;
  json circuits_json = json::array();
  // ------------------------------------------------------------ static field
  json static_json;
  {
    SourceJ J;
    std::map<std::string, double> J0;  // azimuthal current density scale per region
    std::vector<std::unique_ptr<mfem::ParGridFunction>> keep_alive;
    std::vector<std::unique_ptr<mfem::H1_FECollection>> keep_fec;
    std::vector<std::unique_ptr<mfem::ParFiniteElementSpace>> keep_fes;
    auto circuit_of = [&](const std::string& n) -> const spec::Circuit* {
      for (auto& c : d.circuits) if (c.name == n) return &c;
      return nullptr;
    };
    // the current-driven windings and their current densities per ampere-turn (static.inductance), in design order
    struct UnitWinding {
      std::string name;
      int attr;
      std::function<void(const mfem::Vector&, mfem::ElementTransformation&, mfem::Vector&)> J;
      double ampere_turns;
    };
    std::vector<UnitWinding> unit_windings;
    for (auto& w : d.windings) {
      const spec::Circuit* wc = w.circuit.empty() ? nullptr : circuit_of(w.circuit);
      AXMP_REQUIRE(w.circuit.empty() || wc, "winding '" + w.name + "' refers to unknown circuit '" + w.circuit + "'",
                  "/windings");
      AXMP_REQUIRE(!wc || w.type == spec::WindingType::Azimuthal,
                  "3D circuits support azimuthal windings only", "/windings");
      if (w.type == spec::WindingType::Poloidal || w.type == spec::WindingType::Loop) {
        // harmonic current in the winding volume: around its cross-section (poloidal) or around its single loop
        // (loop: racetrack, saddle or any closed coil)
        const bool loopw = w.type == spec::WindingType::Loop;
        const int wattr = P.attr_of_region.at(w.region);
        std::vector<char> in(ne, 0), in_ser(nser, 0);
        for (int e = 0; e < ne; ++e) in[e] = (pm.GetAttribute(e) == wattr);
        for (int s2 = 0; s2 < nser; ++s2) in_ser[s2] = (P.ser_attr[s2] == wattr);
        auto coh = topo::cohomology_h1(*P.serial, in_ser);
        AXMP_REQUIRE(coh.betti1 >= 1, std::string(loopw ? "loop" : "poloidal") + " winding '" + w.name +
                                         "' has no loop for its current (it must enclose a hole)", "/windings");
        AXMP_REQUIRE(!loopw || coh.betti1 == 1,
                    strcat("loop winding '", w.name, "' has ", coh.betti1, " independent loops; it needs exactly one"),
                    "/windings", "Model each closed coil as its own region.");
        // ND1 fields (serial mesh, global edge numbering) and azimuthal periods of the generators
        auto nd1_of = [&](const std::vector<double>& h) {
          auto g = std::make_unique<mfem::GridFunction>(P.fes1s.get());
          *g = 0.0;
          mfem::Array<int> dd;
          for (int ed = 0; ed < P.serial->GetNEdges(); ++ed) {
            if (h[ed] == 0.0) continue;
            P.fes1s->GetEdgeDofs(ed, dd);
            if (dd[0] >= 0) (*g)(dd[0]) = h[ed];
            else (*g)(-1 - dd[0]) = -h[ed];
          }
          return g;
        };
        auto paz_of = [&](mfem::GridFunction& g) {  // identical on every rank (serial mesh)
          double num = 0, den = 0;
          mfem::Vector hv(3), x(3);
          for (int e = 0; e < nser; ++e) {
            if (!in_ser[e]) continue;
            mfem::ElementTransformation* T = P.serial->GetElementTransformation(e);
            const auto& ir = mfem::IntRules.Get(P.serial->GetElementBaseGeometry(e), 4);
            for (int q = 0; q < ir.GetNPoints(); ++q) {
              T->SetIntPoint(&ir.IntPoint(q));
              T->Transform(ir.IntPoint(q), x);
              g.GetVectorValue(*T, ir.IntPoint(q), hv);
              double rho = std::hypot(x(0), x(1));
              if (rho < 1e-12) continue;
              double wq = ir.IntPoint(q).weight * T->Weight();
              num += wq * (-hv(0) * x(1) + hv(1) * x(0)) / rho;
              den += wq / (2 * pi * rho);
            }
          }
          return den > 0 ? num / den : 0.0;
        };
        std::vector<double> h(P.serial->GetNEdges(), 0.0);
        auto wcuts = geometric_cuts(*P.serial, in_ser);
        auto pc = std::find_if(wcuts.begin(), wcuts.end(), [&](const CutCochain& c) { return c.type == (loopw ? 0 : 1); });
        if (loopw) {
          h = (pc != wcuts.end() && coh.betti1 == 1) ? pc->h : coh.cochains[0];
        } else if (pc != wcuts.end()) {
          h = pc->h;  // exact poloidal cut cochain, unit period
          log(2, "  winding uses the geometric poloidal cut");
        } else if (coh.betti1 == 1) {
          h = coh.cochains[0];
        } else {
          // combination with zero azimuthal period (purely poloidal)
          std::vector<double> paz;
          for (auto& c : coh.cochains) paz.push_back(paz_of(*nd1_of(c)));
          log(2, strcat("  winding generators: P_az = ", paz[0], ", ", paz[1]));
          int k = static_cast<int>(std::max_element(paz.begin(), paz.end(), [](double x, double y) {
                    return std::fabs(x) < std::fabs(y); }) - paz.begin());
          int j = k == 0 ? 1 : 0;
          for (size_t ed = 0; ed < h.size(); ++ed) h[ed] = paz[k] * coh.cochains[j][ed] - paz[j] * coh.cochains[k][ed];
          if (coh.betti1 > 2) warnings.push_back("winding '" + w.name + "' has more than two independent loops; using a poloidal combination of the first two");
        }
        const double gmin = unit_period(h);
        AXMP_REQUIRE(gmin > 0, strcat("winding '", w.name, "': empty poloidal cochain"), "/windings");
        for (double& v : h) v /= gmin;
        auto E0s = nd1_of(h);
        const double paz_w = paz_of(*E0s);
        auto E0 = std::make_unique<mfem::ParGridFunction>(P.fes1.get());
        {
          SerialFieldCoefficient E0c(*P.serial, *E0s, P.loc2ser);
          E0->ProjectCoefficient(E0c);  // exact: the same ND1 space on the partitioned mesh
        }
        if (!loopw) {
          AXMP_REQUIRE(std::fabs(paz_w) < 1e-2,
                      strcat("poloidal winding '", w.name, "': its region has no loop around its cross-section (the only "
                             "current loop found circulates around the axis, period ", paz_w, ")"),
                      "/windings", "A poloidal winding needs a hollow (ring-shaped) cross-section; use type 'azimuthal' "
                      "for a current around the axis.");
        }
        // harmonic projection: solve int grad phi . grad v = int E0 . grad v on the winding (Neumann)
        keep_fec.push_back(std::make_unique<mfem::H1_FECollection>(std::max(1, P.order), 3));
        keep_fes.push_back(std::make_unique<mfem::ParFiniteElementSpace>(&pm, keep_fec.back().get()));
        mfem::ParFiniteElementSpace& h1 = *keep_fes.back();
        mfem::Vector sig(max_attr);
        sig = 0.0;
        sig(wattr - 1) = 1.0;
        mfem::PWConstCoefficient sigma(sig);
        mfem::ParBilinearForm kf(&h1);
        kf.AddDomainIntegrator(new mfem::DiffusionIntegrator(sigma));
        kf.Assemble();
        mfem::VectorGridFunctionCoefficient E0c(E0.get());
        mfem::ScalarVectorProductCoefficient sE0(sigma, E0c);
        mfem::ParLinearForm rf(&h1);
        rf.AddDomainIntegrator(new mfem::DomainLFGradIntegrator(sE0));
        rf.Assemble();
        auto phi = std::make_unique<mfem::ParGridFunction>(&h1);
        *phi = 0.0;
        mfem::Array<int> inw(h1.GetVSize());
        inw = 0;
        mfem::Array<int> dd;
        for (int e = 0; e < ne; ++e) {
          if (!in[e]) continue;
          h1.GetElementDofs(e, dd);
          for (int x : dd) inw[x] = 1;
        }
        h1.Synchronize(inw);  // winding DOFs shared with other ranks
        // anchor: the winding DOF with the smallest global number
        long long anchor_g = std::numeric_limits<long long>::max();
        for (int i = 0; i < h1.GetVSize(); ++i)
          if (inw[i]) anchor_g = std::min<long long>(anchor_g, h1.GetGlobalTDofNumber(i));
        MPI_Allreduce(MPI_IN_PLACE, &anchor_g, 1, MPI_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
        mfem::Array<int> ess;
        for (int i = 0; i < h1.GetVSize(); ++i)
          if (!inw[i] || h1.GetGlobalTDofNumber(i) == anchor_g) {
            int t = h1.GetLocalTDofNumber(i);
            if (t >= 0) ess.Append(t);
          }
        ess.Sort();
        ess.Unique();
        mfem::OperatorPtr Kop;
        mfem::Vector X, B;
        keep_eliminated_rows(kf, ess);  // the DOFs outside the winding: zero rows (hypre on a GPU would drop them)
        kf.FormLinearSystem(ess, *phi, rf, Kop, X, B);
        mfem::HypreBoomerAMG amg(*Kop.As<mfem::HypreParMatrix>());
        amg.SetPrintLevel(0);
        mfem::HyprePCG pcg(*Kop.As<mfem::HypreParMatrix>());
        pcg.SetTol(1e-12);
        pcg.SetMaxIter(800);
        pcg.SetPrintLevel(0);
        pcg.SetPreconditioner(amg);
        pcg.Mult(B, X);
        {
          int it;
          pcg.GetNumIterations(it);
          if (it >= 800)
            warnings.push_back("poloidal winding '" + w.name +
                               "': the current-distribution solve reached its iteration cap." + worst_elements_note(P));
        }
        kf.RecoverFEMSolution(X, rf, *phi);
        // current = int |E|^2 dV (sigma = 1, unit period); sign from J_z on the inner leg
        double pw = 0, jz_inner = 0, rmin = 1e300, rmax = 0, mdir = 0, mv[3] = {0, 0, 0};  // mdir: moment . axis (loop windings)
        double ax[3] = {w.axis_direction.x, w.axis_direction.y, w.axis_direction.z};
        mfem::Vector ev(3), gp(3), x(3);
        mfem::Array<int> vv;
        for (int e = 0; e < ne; ++e) {
          if (!in[e]) continue;
          pm.GetElementVertices(e, vv);
          for (int v : vv) {
            const double* xv = pm.GetVertex(v);
            double r = std::hypot(xv[0], xv[1]);
            rmin = std::min(rmin, r);
            rmax = std::max(rmax, r);
          }
        }
        rmin = allmin(rmin);
        rmax = allmax(rmax);
        const double rmid = 0.5 * (rmin + rmax);
        for (int e = 0; e < ne; ++e) {
          if (!in[e]) continue;
          mfem::ElementTransformation* T = pm.GetElementTransformation(e);
          const auto& ir = mfem::IntRules.Get(pm.GetElementBaseGeometry(e), 2 * P.order + 2);
          for (int q = 0; q < ir.GetNPoints(); ++q) {
            T->SetIntPoint(&ir.IntPoint(q));
            T->Transform(ir.IntPoint(q), x);
            E0->GetVectorValue(*T, ir.IntPoint(q), ev);
            phi->GetGradient(*T, gp);
            ev -= gp;
            double wq = ir.IntPoint(q).weight * T->Weight();
            pw += (ev * ev) * wq;
            if (std::hypot(x(0), x(1)) < rmid) jz_inner += ev(2) * wq;
            const double xo[3] = {x(0) - w.axis_origin.x, x(1) - w.axis_origin.y, x(2) - w.axis_origin.z};
            const double mx[3] = {xo[1] * ev(2) - xo[2] * ev(1), xo[2] * ev(0) - xo[0] * ev(2), xo[0] * ev(1) - xo[1] * ev(0)};
            mdir += 0.5 * (mx[0] * ax[0] + mx[1] * ax[1] + mx[2] * ax[2]) * wq;
            for (int k = 0; k < 3; ++k) mv[k] += 0.5 * mx[k] * wq;
          }
        }
        pw = allsum(pw);
        jz_inner = allsum(jz_inner);
        mdir = allsum(mdir);
        allsum(mv, 3);
        if (loopw) {
          const double an = std::sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]);
          const double mn = std::sqrt(mv[0] * mv[0] + mv[1] * mv[1] + mv[2] * mv[2]);
          AXMP_REQUIRE(std::fabs(mdir) >= 0.1 * mn * an,
                      strcat("loop winding '", w.name, "': its magnetic moment (", mv[0], ", ", mv[1], ", ", mv[2],
                             ") is nearly perpendicular to axis.direction, so the current direction is undefined"),
                      "/windings", "Set axis.direction along the coil's axis (the moment of a right-handed current).");
        }
        AXMP_REQUIRE(pw > 0, "poloidal winding '" + w.name + "' carries no current", "/windings");
        log(2, strcat("  winding '", w.name, "': gmin ", gmin, ", int|E|^2 = ", pw, ", P_az(final) = ", paz_w,
                      ", inner-leg Jz sign ", jz_inner));
        const double sgn = loopw ? (mdir >= 0 ? 1.0 : -1.0) : (jz_inner >= 0 ? 1.0 : -1.0);
        const double scale = sgn * w.ampere_turns / pw;
        mfem::ParGridFunction* E0p = E0.get();
        mfem::ParGridFunction* php = phi.get();
        J.by_attr[wattr] = [E0p, php, scale](const mfem::Vector&, mfem::ElementTransformation& T, mfem::Vector& V) {
          mfem::Vector a(3), g(3);
          E0p->GetVectorValue(T, T.GetIntPoint(), a);
          php->GetGradient(T, g);
          for (int i = 0; i < 3; ++i) V(i) = scale * (a(i) - g(i));
        };
        unit_windings.push_back({w.name, wattr,
                                 [E0p, php, su = sgn / pw](const mfem::Vector&, mfem::ElementTransformation& T, mfem::Vector& V) {
                                   mfem::Vector a(3), g(3);
                                   E0p->GetVectorValue(T, T.GetIntPoint(), a);
                                   php->GetGradient(T, g);
                                   for (int i = 0; i < 3; ++i) V(i) = su * (a(i) - g(i));
                                 },
                                 w.ampere_turns});
        keep_alive.push_back(std::move(E0));
        keep_alive.push_back(std::move(phi));
        log(1, strcat(loopw ? "loop" : "poloidal", " winding '", w.name, "': b1 = ", coh.betti1,
                      ", harmonic current normalized"));
        continue;
      }
      // J0 = NI / int dV / (2 pi rho)
      double denom = 0;
      mfem::Vector x(3);
      for (int e = 0; e < ne; ++e) {
        if (P.elem_region[e] != w.region) continue;
        mfem::ElementTransformation* T = pm.GetElementTransformation(e);
        const auto& ir = mfem::IntRules.Get(pm.GetElementBaseGeometry(e), 4);
        for (int q = 0; q < ir.GetNPoints(); ++q) {
          T->SetIntPoint(&ir.IntPoint(q));
          T->Transform(ir.IntPoint(q), x);
          double phi[3], rho;
          azimuthal(x, w.axis_origin, w.axis_direction, phi, rho);
          denom += ir.IntPoint(q).weight * T->Weight() / (2 * pi * std::max(rho, 1e-300));
        }
      }
      denom = allsum(denom);
      AXMP_REQUIRE(denom > 0, "winding region '" + w.region + "' has no volume", "/windings");
      auto o2 = w.axis_origin;
      auto a2 = w.axis_direction;
      if (wc && wc->kind == spec::Circuit::Kind::Persistent) {
        // unit circuit current: ampere-turns = turns
        const double ju = w.turns / denom;
        auto it = std::find_if(circs.begin(), circs.end(), [&](const Circ3& c) { return c.name == wc->name; });
        if (it == circs.end()) {
          circs.push_back({wc->name, wc->flux_linkage, 0.0, mfem::Vector(), {}});
          it = circs.end() - 1;
        }
        it->unit_J.push_back({P.attr_of_region.at(w.region), [ju, o2, a2](const mfem::Vector& xx, mfem::Vector& V) {
                                double phi[3], rho;
                                azimuthal(xx, o2, a2, phi, rho);
                                for (int k = 0; k < 3; ++k) V(k) = ju * phi[k];
                              }});
        continue;
      }
      const double NI = wc ? w.turns * wc->current : w.ampere_turns;  // powered circuit: a fixed source
      double j0 = NI / denom;
      J.by_attr[P.attr_of_region.at(w.region)] = [j0, o2, a2](const mfem::Vector& xx, mfem::ElementTransformation&,
                                                               mfem::Vector& V) {
        double phi[3], rho;
        azimuthal(xx, o2, a2, phi, rho);
        V(0) = j0 * phi[0];
        V(1) = j0 * phi[1];
        V(2) = j0 * phi[2];
      };
      unit_windings.push_back({w.name, P.attr_of_region.at(w.region),
                               [ju = 1.0 / denom, o2, a2](const mfem::Vector& xx, mfem::ElementTransformation&, mfem::Vector& V) {
                                 double phi[3], rho;
                                 azimuthal(xx, o2, a2, phi, rho);
                                 for (int k = 0; k < 3; ++k) V(k) = ju * phi[k];
                               },
                               NI});
    }
    AXMP_REQUIRE(circs.empty() || !nonlinear, "persistent circuits with nonlinear iron are not available in 3D yet",
                "/circuits", "Use the axisymmetric engine, or linear iron (material kind 'linear').");
    // assembled unit sources of the persistent circuits
    for (auto& c : circs) {
      SourceJ Jc;
      for (auto& [attr, f] : c.unit_J) {
        auto ff = f;
        Jc.by_attr[attr] = [ff](const mfem::Vector& xx, mfem::ElementTransformation&, mfem::Vector& V) { ff(xx, V); };
      }
      mfem::ParLinearForm bc(&fes);
      bc.AddDomainIntegrator(new mfem::VectorFEDomainLFIntegrator(Jc));
      bc.Assemble();
      c.b.SetSize(fes.GetTrueVSize());
      bc.ParallelAssemble(c.b);
    }
    mfem::Vector b(fes.GetTrueVSize());  // assembled source (true dofs)
    {
      mfem::ParLinearForm bl(&fes);
      bl.AddDomainIntegrator(new mfem::VectorFEDomainLFIntegrator(J));
      bl.Assemble();
      bl.ParallelAssemble(b);
    }
    // With a background and nonlinear iron, Newton's right-hand side is the winding load alone (the background
    // enters through F in every magnetic element); the background load below serves the initial guess only.
    mfem::Vector b_newton;
    if (bgnl) b_newton = b;
    // the initial guess with a background and nonlinear iron ("transparent"): iron at nu_vac, so that it starts at
    // B_bg plus the field of the other sources; linear magnetic materials at their own reluctivity
    mfem::Vector nu_transparent(nu_attr);
    if (nonlinear)
      for (int s2 = 0; s2 < nser; ++s2)
        if (ser_mat[s2]->kind == spec::MaterialKind::Iron) nu_transparent(P.ser_attr[s2] - 1) = 1.0 / mu0;
    // the background's load on magnetic materials at the reluctivities nu (per attribute): -(nu - nu0) B_bg
    class BgMag : public mfem::VectorCoefficient {
     public:
      BgMag(const Model3D::Impl& p, const mfem::Vector& nu, int shell)
          : mfem::VectorCoefficient(3), p_(p), nu_(nu), shell_(shell) {}
      void Eval(mfem::Vector& V, mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip) override {
        V.SetSize(3);
        V = 0.0;
        if (shell_ > 0 && T.Attribute == shell_) return;
        const double dn = nu_(T.Attribute - 1) - 1.0 / mu0;
        if (dn == 0.0) return;
        mfem::Vector x(3);
        T.Transform(ip, x);
        double bb[3];
        p_.bg_at(x, bb);
        for (int k = 0; k < 3; ++k) V(k) = -dn * bb[k];
      }
     private:
      const Model3D::Impl& p_;
      const mfem::Vector& nu_;
      int shell_;
    };
    auto background_load = [&](mfem::VectorCoefficient& f, mfem::Vector& tb) {
      mfem::ParLinearForm bl(&fes);
      bl.AddDomainIntegrator(new mfem::VectorFEDomainLFCurlIntegrator(f));
      bl.Assemble();
      tb.SetSize(fes.GetTrueVSize());
      bl.ParallelAssemble(tb);
    };
    if (P.bg) {  // linear magnetic materials: curl((nu - nu0) B_bg) drives the reaction field
      BgMag bgm(P, bgnl ? nu_transparent : nu_attr, shell.attr);
      mfem::Vector tb;
      background_load(bgm, tb);
      b += tb;
    }
    std::vector<Body> bodies = build_bodies(false, P.body_static, &body_static_ser);
    {
      mfem::Array<int> ess0;
      essential(P.body_static, ess0);
      mfem::Vector B0(b), B1;
      for (int i : ess0) B0(i) = 0.0;
      B1 = B0;
      clean(P.body_static, ess0, B1);
      for (int i : ess0) B1(i) = 0.0;
      mfem::Vector D(B0);
      D -= B1;
      const double nB0 = gnorm(B0), incompat = nB0 > 0 ? gnorm(D) / nB0 : 0.0;
      log(1, strcat("  static source: non-solenoidal fraction ", incompat));
      if (incompat > 1e-2)
        warnings.push_back(strcat("winding currents are not divergence-free (fraction ", incompat,
                                  " removed); azimuthal windings must be closed rings about their axis. Results are NOT reliable"));
    }
    std::vector<std::vector<MasterSpec>> ms(bodies.size());
    for (size_t bi = 0; bi < bodies.size(); ++bi) {
      const spec::Superconductor* st = state_of(bodies[bi].names);
      spec::Constraint az = st ? st->azimuthal : spec::Constraint{}, pol = st ? st->poloidal : spec::Constraint{};
      auto nontrivial = [](const spec::Constraint& c) { return c.kind == spec::Constraint::Kind::Flux || c.value != 0; };
      for (size_t j = 0; j < bodies[bi].lifts.size(); ++j) {
        double paz = bodies[bi].period_az[j];
        bool is_az = std::fabs(paz) > 0.5;
        if (bodies[bi].geo_type[j] < 0 && (nontrivial(az) || nontrivial(pol))) {
          throw Error("superconducting body '" + bodies[bi].names.front() + "': its loops are not loops about the z axis "
                      "(no exact geometric cut), so azimuthal/poloidal constraints cannot be assigned", "/superconductors",
                      "Only the default state (zero net currents) is supported for such bodies in 3D.");
        }
        const spec::Constraint& c = is_az ? az : pol;
        if (bodies[bi].lifts.size() > 1 && c.value != 0 && bodies[bi].geo_type[j] < 0) {
          throw Error("superconducting body '" + bodies[bi].names.front() + "' has several independent loops; "
                      "only zero net currents or zero fluxes are supported for it in 3D", "/superconductors");
        }
        if (c.kind == spec::Constraint::Kind::Flux) {
          AXMP_REQUIRE(is_az || c.value == 0, "nonzero poloidal flux constraints are not supported in 3D yet", "/superconductors");
          ms[bi].push_back({true, is_az ? c.value / paz : 0.0});
        } else {
          AXMP_REQUIRE(is_az || c.value == 0, "nonzero poloidal net currents are not supported in 3D yet", "/superconductors");
          // reaction conjugate to the lift coefficient = current x period
          ms[bi].push_back({false, c.value * (is_az ? paz : 1.0)});
        }
      }
    }
    P.A_lab = std::make_unique<mfem::ParGridFunction>(&fes);
    json jb;
    log(1, "solving static field (3D)");
    if (!nonlinear) {
      solve_with_bodies(bodies, P.body_static, ms, b, *P.A_lab, jb, true);
    } else {
      // ---- the static nonlinear solve: Newton stages at drive factors (newton_continuation.hpp). A stage at factor f
      // solves the design with every drive times f: the windings' load, the background (through P.bg_scale: the law at
      // B_tot, the merit, the bodies' offsets -f Pi(A_bg)), the fixed fluxoids and the prescribed net currents. A
      // stage from factor 0 starts from the initial guess at f; a later one from the accepted state, its body values
      // moved to f (they are linear in the drives).
      const spec::StaticSolverSpec& ss = d.solver.statics;
      // the Newton record (initial guess, totals, stages, statistics, reason) of every nonlinear solve
      newton_record = true;
      // The default of solver.static.linear.tolerance (not written): inexact steps where they were measured to pay
      // and to reach the solution (docs/validation/ams_robustness.md): PCG with AMS built on the tangent for every
      // step, laws with an energy (the tangent is the merit's Hessian), no free master (a body with a prescribed net
      // current: its lift solves stay at the fixed tolerance, so inexact steps did not pay) and no circuit. Elsewhere
      // the fixed tolerance, until measured.
      if (!nlin.tolerance_given) {
        bool masters = false;
        for (const auto& v : ms)
          for (const auto& x : v) masters = masters || !x.fixed;
        // every 3D law is an isotropic BHLaw in P.elem_bh today (its tangent is always symmetric, so this check
        // cannot fail yet): a law routed elsewhere must be checked here before it can take the default
        bool energy = true;
        for (const BHLaw* law : P.elem_bh) energy = energy && (!law || law->symmetric_tangent());
        energy = allmax(energy ? 0.0 : 1.0) == 0.0;
        const bool fgmres = nlin.krylov >= 0 ? nlin.krylov == 1 : so.fgmres != 0;
        nlin.fixed_because = masters               ? "free_masters"
                             : !d.circuits.empty() ? "circuits"
                             : fgmres              ? "fgmres"
                             : nlin.secant         ? "secant_preconditioner"
                             : nlin.lagging > 0    ? "lagging"
                             : !energy             ? "law_without_energy"
                                                   : "";
        nlin.inexact = nlin.fixed_because.empty();
        nlin.record = nlin.record || nlin.inexact;
      }
      newton_guess = !ss.initial_guess.empty() ? ss.initial_guess : (bgnl ? "transparent" : "linear");
      const int max_newton = ss.max_iterations > 0 ? ss.max_iterations : 40;
      newton_max = max_newton;
      const mfem::Vector& b_drive = bgnl ? b_newton : b;  // Newton's right-hand side at the full drive
      // the initial guess's load at the full drive: the windings' load and the background's load on the magnetic
      // materials at the guess's reluctivities (the secant guess builds its own at each factor)
      mfem::Vector b_guess(b);
      if (bgnl && newton_guess == "linear") {
        BgMag bgm(P, nu_attr, shell.attr);
        mfem::Vector tb;
        background_load(bgm, tb);
        b_guess = b_newton;
        b_guess += tb;
      }
      // the bodies' values per unit drive: the background's offsets and the fixed masters (solve_with_bodies' base)
      mfem::ParGridFunction unit_offsets(&fes);
      unit_offsets = 0.0;
      if (P.bg) unit_offsets.SetFromTrueDofs(bg_body_offset(P.body_static));
      for (size_t bi = 0; bi < bodies.size(); ++bi)
        for (size_t j = 0; j < bodies[bi].lifts.size(); ++j)
          if (ms[bi][j].fixed) unit_offsets.Add(ms[bi][j].value, bodies[bi].lifts[j]);
      mfem::ParGridFunction u_acc(&fes);
      json jb_acc;
      int stage_no = 0;
      auto stage = [&](double f, double from, bool extend) -> newton::StageOutcome {
        P.bg_scale = f;
        auto msf = ms;
        for (auto& v : msf)
          for (auto& x : v) x.value *= f;
        mfem::Vector Bf(b_drive);
        Bf *= f;
        const int sidx = stage_no++;
        StageResult r;
        if (extend) {
          // the extension of the previous (capped) stage: from its own final iterate, as it left P.A_lab and jb
        } else if (from == 0.0) {
          // the initial guess at f
          mfem::Vector bg_f(b_guess);
          bg_f *= f;
          std::unique_ptr<mfem::HypreParMatrix> Kg;
          std::unique_ptr<NuTensorCoefficient> nu_g;
          mfem::ParGridFunction zero(&fes);
          zero = 0.0;
          if (newton_guess == "transparent")
            nu_g = std::make_unique<NuTensorCoefficient>(nullptr, P.elem_bh, nu_transparent, false, shell);
          else if (newton_guess == "secant_background")  // the law's secant at B_tot = B_bg (u = 0)
            nu_g = std::make_unique<NuTensorCoefficient>(&zero, P.elem_bh, nu_attr, true, shell, bgp);
          if (newton_guess == "secant_background") {
            // -(nu_sec(|B_bg|) - nu0) B_bg on the elements with a law, -(nu - nu0) B_bg on linear magnetic ones
            class SecantLoad : public mfem::VectorCoefficient {
             public:
              SecantLoad(const Model3D::Impl& p, const std::vector<const BHLaw*>& bh, const mfem::Vector& nu, int sh)
                  : mfem::VectorCoefficient(3), p_(p), bh_(bh), nu_(nu), shell_(sh) {}
              void Eval(mfem::Vector& V, mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip) override {
                V.SetSize(3);
                V = 0.0;
                if (shell_ > 0 && T.Attribute == shell_) return;
                mfem::Vector x(3);
                T.Transform(ip, x);
                double bb[3];
                p_.bg_at(x, bb);
                const BHLaw* law = bh_[T.ElementNo];
                const double dn = (law ? law->nu(magnetic::norm3(bb)) : nu_(T.Attribute - 1)) - 1.0 / mu0;
                for (int k = 0; k < 3; ++k) V(k) = -dn * bb[k];
              }
             private:
              const Model3D::Impl& p_;
              const std::vector<const BHLaw*>& bh_;
              const mfem::Vector& nu_;
              int shell_;
            } sl(P, P.elem_bh, nu_attr, shell.attr);
            mfem::Vector tb;
            background_load(sl, tb);
            bg_f = b_newton;
            bg_f *= f;
            bg_f += tb;
          }
          if (nu_g) {
            mfem::ParBilinearForm ag(&fes);
            auto* ccg = new mfem::CurlCurlIntegrator(*nu_g);
            ccg->SetIntRule(&irq);
            ag.AddDomainIntegrator(ccg);
            ag.AddDomainIntegrator(new mfem::VectorFEMassIntegrator(eps));
            ag.Assemble();
            if (!P.operator_terms.empty())
              for (auto& t : P.operator_terms)
                if (t.add_operator) t.add_operator(ag.SpMat(), OperatorTerms::guess);
            ag.Finalize();
            Kg.reset(ag.ParallelAssemble());
            set_nu_mat(nu_g.get(), OperatorTerms::guess);
            Kcur = Kg.get();
          }
          const int failed0 = solves_failed, its0 = total_its;
          const double tg = timer.seconds();
          solve_with_bodies(bodies, P.body_static, msf, bg_f, *P.A_lab, jb, true);
          lin_tot.guess_krylov_iterations += total_its - its0;
          lin_tot.guess_s += timer.seconds() - tg;
          if (nu_g) {
            set_nu_mat(nullptr);
            Kcur = Kfull.get();
          }
          if (solves_failed != failed0) {
            // the guess's own solve failed: no Newton iteration (a stage of none reports the guess's residual)
            r = newton_static(bodies, P.body_static, msf, Bf, *P.A_lab, jb, sidx, 0, ss.newton_rtol, false);
            r.reason = newton::Reason::linear_solve_failed;
            newton_last = r;
            stage_records.push_back({{"factor", f}, {"from_factor", from}, {"converged", false},
                                     {"reason", newton::name(r.reason)}, {"newton_iterations", 0},
                                     {"relative_residual", r.res}, {"merit_J", r.merit}});
            return {r.reason, 0, r.res};
          }
        } else {
          *P.A_lab = u_acc;
          P.A_lab->Add(f - from, unit_offsets);
          jb = jb_acc;
        }
        r = newton_static(bodies, P.body_static, msf, Bf, *P.A_lab, jb, sidx, max_newton, ss.newton_rtol, false);
        newton_last = r;
        stage_records.push_back({{"factor", f}, {"from_factor", from}, {"converged", r.converged},
                                 {"reason", newton::name(r.reason)}, {"newton_iterations", r.iterations},
                                 {"relative_residual", r.res}, {"merit_J", r.merit}});
        if (extend) stage_records.back()["extension"] = true;
        if (r.converged) {
          u_acc = *P.A_lab;
          jb_acc = jb;
        }
        // the residuals of the stage's iterates (each entry's at its start, then the final one): whether a capped
        // stage is still progressing
        std::vector<double> rr;
        for (const auto& e : r.history) rr.push_back(e.value("relative_residual", std::nan("")));
        rr.push_back(r.res);
        newton::StageOutcome o{r.reason, r.iterations, r.res};
        o.recent_min_residual = newton::recent_minimum(rr);
        return o;
      };
      newton::ContinuationSchedule sched;
      sched.automatic = ss.continuation_auto;
      sched.factors = ss.factors;
      // what the drive's solves add to the results, to be undone if its run is discarded (the fallback below)
      const size_t warnings0 = warnings.size();
      const double max_rel_res0 = max_rel_res;
      const int solves_failed0 = solves_failed;
      newton_result = newton::continuation(sched, stage);
      if (nlin.inexact && newton_result.reason != newton::Reason::converged &&
          newton_result.reason != newton::Reason::law_not_finite) {
        // the drive's stages again, from the initial guess, with fixed-tolerance steps (newton_static); the inexact
        // run is discarded: its steps are counted in static.nonlinear.linear.fallback, its warnings move into
        // fallback_to_fixed (the result is the exact run's, and says only what that run found), its residuals leave
        // solver.max_relative_residual, and the guess's counters restart (they describe the exact run's guess)
        log(1, strcat("  inexact Newton ended ", newton::name(newton_result.reason), " after ", newton_result.iterations,
                      " iterations in ", newton_result.steps.size(), " stage(s): the stages again with fixed-tolerance "
                      "steps"));
        lin_tot.fallback_solve = true;
        lin_tot.fallback_discarded_steps += newton_result.iterations;
        newton_fallback = {{"after_iterations", newton_result.iterations},
                           {"stages", static_cast<int>(newton_result.steps.size())},
                           {"reason", newton::name(newton_result.reason)},
                           {"warnings", std::vector<std::string>(warnings.begin() + static_cast<long>(warnings0),
                                                                 warnings.end())}};
        warnings.erase(warnings.begin() + static_cast<long>(warnings0), warnings.end());
        max_rel_res = max_rel_res0;
        solves_failed = solves_failed0;
        lin_tot.guess_krylov_iterations = 0;
        lin_tot.guess_s = 0;
        fixed_all = true;
        stage_no = 0;
        stage_records = json::array();
        newton_result = newton::continuation(sched, stage);
      }
      // the written state: the final one when the solve converged; otherwise the last accepted stage's (a solution of
      // the design at its factor) when one converged, else the last stage's own iterate at that stage's factor. Every
      // output is the design's at that factor (static.nonlinear.state_factor): the background through P.bg_scale for
      // the rest of the run, the windings' current density below.
      newton_state_factor = 1.0;
      if (newton_result.reason != newton::Reason::converged) {
        if (newton_result.reached_factor > 0) {
          *P.A_lab = u_acc;
          jb = jb_acc;
          newton_state_factor = newton_result.reached_factor;
        } else if (!newton_result.steps.empty()) {
          newton_state_factor = newton_result.steps.back().factor;
        }
      }
      P.bg_scale = newton_state_factor;
      if (newton_state_factor != 1.0)
        for (auto& [attr, fn] : J.by_attr) {
          auto f0 = fn;
          const double sf = newton_state_factor;
          fn = [f0, sf](const mfem::Vector& xx, mfem::ElementTransformation& T, mfem::Vector& V) {
            f0(xx, T, V);
            V *= sf;
          };
        }
      newton_continuation_given = ss.continuation_given;
      // ---- the proximal gauge refresh (stages with eps/2 |u - u_prev|^2 in place of eps/2 |u|^2)
      newton_refresh_max = ss.gauge_refresh > 0 ? ss.gauge_refresh : 0;
      if (newton_refresh_max > 0) refresh_started_by = "solver.static.gauge_refresh";
      // a design with a background and a law runs its stages with the checks below, which measure the bias left
      if (!bgnl && newton_result.reason == newton::Reason::converged && kappa > 0 && newton_refresh_max > 0)
        gauge_refresh(bodies, ms, b_drive, jb, max_newton, ss.newton_rtol);
      newton_diagnostics();
      if (newton_result.reason != newton::Reason::converged) P.newton_reason = newton::name(newton_result.reason);
      if (newton_result.reason == newton::Reason::law_not_finite) {
        P.static_law_finite = law_finite_at_state();
        if (!P.static_law_finite)
          log(2, "  the law is not finite at the written state: the solves at that state take the linear values");
      }
    }
    if (!circs.empty()) {
      // A = A0 + sum_c I_c u_c, with u_c the unit-current field of circuit c (homogeneous body states);
      // the linkages b_c . A must equal the targets
      const int nc = static_cast<int>(circs.size());
      auto ms0 = ms;
      for (auto& v : ms0)
        for (auto& x : v) x.value = 0.0;
      std::vector<std::unique_ptr<mfem::ParGridFunction>> uc(nc);
      for (int c = 0; c < nc; ++c) {
        uc[c] = std::make_unique<mfem::ParGridFunction>(&fes);
        json jtmp;
        log(1, strcat("  persistent circuit '", circs[c].name, "': unit-current solve"));
        solve_with_bodies(bodies, P.body_static, ms0, circs[c].b, *uc[c], jtmp, false);
      }
      Eigen::MatrixXd M(nc, nc);
      Eigen::VectorXd r(nc);
      std::vector<double> lscale(nc);  // linkage scale for the residual check
      mfem::Vector U(fes.GetTrueVSize());
      P.A_lab->GetTrueDofs(U);
      std::vector<double> lam_bg(nc, 0.0);  // background linkage: int J_unit . A_bg dV
      if (P.bg) {
        for (int c = 0; c < nc; ++c) {
          mfem::Vector x(3), Ju(3);
          for (auto& [attr, f] : circs[c].unit_J) {
            for (int e = 0; e < ne; ++e) {
              if (pm.GetAttribute(e) != attr) continue;
              mfem::ElementTransformation* T = pm.GetElementTransformation(e);
              const auto& ir = mfem::IntRules.Get(pm.GetElementBaseGeometry(e), 2 * P.order + 2);
              for (int q = 0; q < ir.GetNPoints(); ++q) {
                T->SetIntPoint(&ir.IntPoint(q));
                T->Transform(ir.IntPoint(q), x);
                f(x, Ju);
                double bb[3], aa[3];
                P.bg_at(x, bb, aa);
                lam_bg[c] += (Ju(0) * aa[0] + Ju(1) * aa[1] + Ju(2) * aa[2]) * ir.IntPoint(q).weight * T->Weight();
              }
            }
          }
          lam_bg[c] = allsum(lam_bg[c]);
        }
      }
      for (int c = 0; c < nc; ++c) {
        const double bu = gdot(circs[c].b, U) + lam_bg[c];
        r(c) = circs[c].target - bu;
        lscale[c] = std::max(std::fabs(circs[c].target), std::fabs(bu));
        for (int k = 0; k < nc; ++k) {
          mfem::Vector Uk(fes.GetTrueVSize());
          uc[k]->GetTrueDofs(Uk);
          M(c, k) = gdot(circs[c].b, Uk);
        }
      }
      Eigen::VectorXd I = M.fullPivLu().solve(r);
      for (int c = 0; c < nc; ++c) {
        circs[c].current = I(c);
        P.A_lab->Add(I(c), *uc[c]);
      }
      P.A_lab->GetTrueDofs(U);
      for (int ci = 0; ci < nc; ++ci) {
        auto& c = circs[ci];
        const double got = gdot(c.b, U) + lam_bg[ci];
        circuits_json.push_back({{"name", c.name}, {"current_A", c.current}, {"flux_linkage_Wb", got},
                                 {"target_Wb", c.target}});
        if (std::fabs(got - c.target) > 1e-8 * std::max({lscale[ci], std::fabs(got), 1e-300}))
          warnings.push_back(strcat("circuit '", c.name, "': flux linkage ", got, " Wb differs from its target ",
                                    c.target, " Wb"));
        // the circuit current is part of the static source (forces, reports)
        for (auto& [attr, f] : c.unit_J) {
          auto ff = f;
          const double Ic = c.current;
          J.by_attr[attr] = [ff, Ic](const mfem::Vector& xx, mfem::ElementTransformation&, mfem::Vector& V) {
            ff(xx, V);
            V *= Ic;
          };
        }
      }
      jb = json();  // body reactions of the superposed solution are not recomputed
    }
    P.have_lab = true;
    P.view_body_static = body_static_ser;
    // With a background, the interaction potential (docs/design_format.md, "Energies and forces with magnetic
    // materials") of the reaction field u:
    //   Pi_c = int [w(B_tot) - nu_vac |B_bg|^2 / 2 - nu_vac B_bg . curl u] - int J . (u + A_bg) - sum I_k alpha_k
    // over all space without the gauge mass: in magnetic elements as written (linear: nu |curl u|^2 / 2 +
    // (nu - nu_vac) B_bg . curl u + (nu - nu_vac) |B_bg|^2 / 2), nu |curl u|^2 / 2 elsewhere (a superconductor's
    // elements, where curl u = -B_bg, included), 1/2 B . nu_eff B in the mapped shell (the exterior part); J the driven
    // windings (a persistent circuit's current is a multiplier of the Lagrangian, which holds its linkage); the last
    // sum over the superconducting loops with a prescribed net current I_k and fluxoid coefficient alpha_k.
    // Without a background, the co-energy int (H . B - w) (equal to the energy for linear media).
    std::set<int> circuit_attrs;
    for (const auto& c : circs)
      for (const auto& uj : c.unit_J) circuit_attrs.insert(uj.first);
    const bool magnetic_regions = std::any_of(ser_mat.begin(), ser_mat.end(), [](auto* m) {
      return m->kind == spec::MaterialKind::Iron || (m->kind == spec::MaterialKind::Linear && m->mu_r != 1.0);
    });
    auto potentials = [&](json& st) {
      // the interaction potential with a background or a persistent circuit (the Lagrangian at the solution, the same
      // formula with B_bg = 0 without a background); the co-energy without a background
      const bool want_pi = P.bg || !circs.empty(), want_co = !P.bg && magnetic_regions;
      if (!want_pi && !want_co) return;
      const mfem::ParGridFunction& u = *P.A_lab;
      const double nu0 = 1.0 / mu0;
      double W[5] = {0, 0, 0, 0, 0};  // field part, shell part, superconductors' part, -int J . A_bg, co-energy - energy
      mfem::Vector c(3), x(3), Jq(3), uq(3);
      for (int e = 0; e < ne; ++e) {
        mfem::ElementTransformation* T = pm.GetElementTransformation(e);
        const auto& ir = mfem::IntRules.Get(pm.GetElementBaseGeometry(e), 2 * P.order + 1);
        const double nu_e = nu_attr(pm.GetAttribute(e) - 1);
        const BHLaw* law = P.elem_bh[e];
        const bool mag = !in_shell(e) && magnetic_element(law, nu_e);
        const bool sc = P.body_static[e] >= 0;
        if (!want_pi && (!law || in_shell(e))) continue;
        for (int q = 0; q < ir.GetNPoints(); ++q) {
          const mfem::IntegrationPoint& ip = ir.IntPoint(q);
          T->SetIntPoint(&ip);
          u.GetCurl(*T, c);
          const double w = ip.weight * T->Weight(), B2 = c * c;
          if (want_co && law && !in_shell(e)) {  // (H . B - w) - w = nu |B|^2 - 2 w in a law's elements
            const double B = std::sqrt(B2);
            W[4] += (law->nu(B) * B2 - 2.0 * law->energy(B)) * w;
          }
          if (!want_pi) continue;
          if (in_shell(e)) {
            mfem::DenseMatrix K;
            shell.tensor(*T, ip, nu_e, K);
            W[1] += 0.5 * K.InnerProduct(c, c) * w;
            continue;
          }
          if (mag) {
            double bb[3] = {0.0, 0.0, 0.0};
            if (P.bg) background_at(P, *T, ip, bb);
            const double bc = bb[0] * c(0) + bb[1] * c(1) + bb[2] * c(2), b2 = magnetic::dot3(bb, bb);
            if (law) {
              const double Bt[3] = {bb[0] + c(0), bb[1] + c(1), bb[2] + c(2)};
              W[0] += (law->energy(magnetic::norm3(Bt)) - 0.5 * nu0 * b2 - nu0 * bc) * w;
            } else {
              W[0] += (0.5 * nu_e * B2 + (nu_e - nu0) * bc + 0.5 * (nu_e - nu0) * b2) * w;
            }
          } else if (sc) {
            W[2] += 0.5 * nu_e * B2 * w;
          } else {
            W[0] += 0.5 * nu_e * B2 * w;
          }
        }
        const int a = pm.GetAttribute(e);
        if (!want_pi || in_shell(e) || !J.by_attr.count(a) || circuit_attrs.count(a)) continue;
        const auto& irs = mfem::IntRules.Get(pm.GetElementBaseGeometry(e), 2 * P.order + 2);
        for (int q = 0; q < irs.GetNPoints(); ++q) {
          const mfem::IntegrationPoint& ip = irs.IntPoint(q);
          T->SetIntPoint(&ip);
          T->Transform(ip, x);
          J.Eval(Jq, *T, ip);
          u.GetVectorValue(*T, ip, uq);
          double bb[3], aa[3];
          P.bg_at(x, bb, aa);
          const double w = ip.weight * T->Weight();
          W[0] -= (Jq * uq) * w;
          W[3] -= (Jq(0) * aa[0] + Jq(1) * aa[1] + Jq(2) * aa[2]) * w;
        }
      }
      // the extra terms of the static problem (Impl::operator_terms, docs/developer/design_notes.md): this rank's share
      // of Pi_c's field part, in the energy functional's mode with a background (the merit, 3) or without (the stored
      // energy, 1). Their co-energy less energy is zero for a linear term; a nonlinear term would need a mode for it.
      if (want_pi && !P.operator_terms.empty())
        for (auto& t : P.operator_terms)
          if (t.energy) W[0] += t.energy(u, P.bg ? 3 : 1);
      allsum(W, 5);
      if (want_co) st["coenergy_J"] = st["energy_J"].get<double>() + W[4];
      if (!want_pi) return;
      double loops = 0;  // prescribed net currents times their fluxoid coefficients
      if (jb.is_array())
        for (const auto& bj : jb)
          for (const auto& g : bj.value("generators", json::array()))
            if (g.value("constraint", "") == "net current")
              loops += g.value("net_current_A", 0.0) * g.value("fluxoid_coefficient", 0.0);
      st["interaction_potential_J"] = W[0] + W[1] + W[2] + W[3] - loops;
      st["interaction_potential_parts"] = {
          {"exterior_J", W[1]},
          {"exterior_radius_m", shell.attr > 0 ? shell.R1 : P.mesh_info.value("domain_radius", 0.0)},
          {"superconductors_J", W[2]},
          {"windings_background_J", W[3]}};
    };
    // the static state's results (again after a gauge-refresh stage of a design with a background)
    auto static_state = [&]() {
      if (P.nranks > 1) P.view_A_lab = gather(*P.A_lab);
      if (bgnl)  // not defined (static.energy_undefined); present and null, never omitted
        static_json = {{"energy_J", nullptr}, {"reaction_secant_form_J", energy(*P.A_lab, 4)}, {"bodies", jb}};
      else
        static_json = {{"energy_J", energy(*P.A_lab, nonlinear ? 1 : 0)}, {"bodies", jb}};
      potentials(static_json);
      if (!circuits_json.empty()) static_json["circuits"] = circuits_json;
      if (nonlinear) static_json["nonlinear"] = newton_diag;
    };
    static_state();

    // ---- the checks of the background and the gauge bias, for a design with a background and a nonlinear law
    // only; their values are written to the results whether or not they fire (static.background_checks,
    // static.nonlinear.gauge); every sum is reduced over the ranks.
    //
    // background.not_curl_free: for each magnetic region R, the background's load nu_vac B_bg . curl phi_i over R, for
    // the DOFs i whose every adjacent element lies in R, against the same DOFs' azimuthal moments phi_i . e_phi (the
    // backgrounds are axisymmetric, so curl B_bg is azimuthal): J_R = |f| / |m| is the equivalent current density
    // (exact for a uniform azimuthal current), K_R = J_R t_R the sheet over R's thickness t_R = 2 V_R / S_R, mu0 K_R the
    // scale of the field it changes. A region without such DOFs (one element across) is not evaluated, and says so.
    // Reported when mu0 K_R exceeds 1 % of the reference field: the smallest RMS |B_tot| over the named regions that
    // are neither magnetic nor superconducting (the quiet volumes the user can name), or, without one, over the
    // magnetic regions.
    //
    // background.cancellation: where the reaction cancels the background (a shielded volume), the computed field is a
    // small difference of the two, and the background's shape enters its error through the reaction's approximation:
    // writing u = -c A_bg + u_s with the cancelled fraction c = clip(-<curl u, B_bg> / <B_bg, B_bg>, 0, 1), that part
    // of the error is c |B_bg - curl(I_h A_bg)| (I_h the interpolant in the static problem's space). The indicator is
    // c |B_bg - curl(I_h A_bg)| / |B_tot| over the patch of each element and its face neighbours (L2 sums, so that a
    // point null does not fire it), over every element that is neither superconducting nor in the mapped shell, the
    // unnamed air included, of the patches that lie wholly inside a grid (a grid's edge, where A_bg jumps to zero, is
    // no shielding error) and are shielded (RMS |B_tot| below half the RMS |B_bg| on the patch: elsewhere, inside a
    // winding whose field is the background for example, the reaction does not carry -A_bg and the interpolation
    // error of the background is not amplified). The largest patch value is reported with its place: a lower estimate
    // of the error of the shielded field, not a bound. Reported above 1 %.
    //
    // static.gauge_bias: to first order the gauge mass is a current -M_eps u in the equation for u, which in a shielded
    // volume (u close to -A_bg) biases the small field there. One more linear solve with the converged tangent,
    // K_T du = -M_eps u, gives that bias: |curl du| against |B_tot|, per region over the region and over its shielded
    // patches (each over the patch's elements of the centre element's class, magnetic or not). The value is always
    // reported; the warning fires above 1e-6 (the solves' own error in a cavity shielded by a factor S is about
    // 4e-12 S of its field at the default tolerances, 2e-8 behind a single shell, so a threshold at the solver
    // tolerance would fire on nearly every shielded design). Above the threshold the proximal gauge refresh runs
    // (see gauge_refresh above), after each stage the same solve with the stage's change of u in place of u.
    if (bgnl && nmag > 0) {
      const double kThreshold = 1e-2;
      const double kGaugeThreshold = 1e-6;  // the static.gauge_bias warning
      std::map<std::string, int> mag_index;
      for (int k = 0; k < nmag; ++k) mag_index[mag_regions[k].name] = k;
      std::vector<std::string> named;  // the design's meshed regions, in its order
      for (const spec::Region& g : d.regions)
        if (P.attr_of_region.count(g.name) && std::find(named.begin(), named.end(), g.name) == named.end())
          named.push_back(g.name);
      auto region_label = [&](const std::string& reg) {  // null: the unnamed air
        return std::find(named.begin(), named.end(), reg) != named.end() ? json(reg) : json(nullptr);
      };
      auto region_text = [&](const std::string& reg) {
        return std::find(named.begin(), named.end(), reg) != named.end() ? "region '" + reg + "'"
                                                                          : std::string("the unnamed vacuum");
      };
      // the regions' volume and boundary area (serial mesh, the same on every rank)
      std::map<std::string, double> vol, area;
      for (int s2 = 0; s2 < nser; ++s2) vol[ser_region[s2]] += P.serial->GetElementVolume(s2);
      {
        const mfem::IntegrationRule& irf = mfem::IntRules.Get(mfem::Geometry::TRIANGLE, 2 * std::max(P.order, 1));
        for (int f = 0; f < P.serial->GetNumFaces(); ++f) {
          int e1 = -1, e2 = -1;
          P.serial->GetFaceElements(f, &e1, &e2);
          if (e2 >= 0 && ser_region[e1] == ser_region[e2]) continue;
          double a = 0;
          mfem::ElementTransformation* Tf = P.serial->GetFaceTransformation(f);
          for (int q = 0; q < irf.GetNPoints(); ++q) {
            Tf->SetIntPoint(&irf.IntPoint(q));
            a += irf.IntPoint(q).weight * Tf->Weight();
          }
          area[ser_region[e1]] += a;
          if (e2 >= 0) area[ser_region[e2]] += a;
        }
      }
      // The passes of the checks: one, or after each gauge-refresh stage one more (the stages run here, where the bias
      // that remains is measured). Each pass keeps its findings and warnings; only the last pass's are emitted.
      const spec::StaticSolverSpec& sst = d.solver.statics;
      bool refresh_ok = true;  // the last refresh stage converged (a failed one ends the refresh)
      for (int pass = 0;; ++pass) {
      std::vector<spec::EmFinding> pass_findings;
      std::vector<std::string> pass_warnings;
      // the gauge bias's first-order field: (K_T + M_eps) du = -M_eps u with du = 0 on the essential DOFs (outer boundary,
      // superconducting bodies), the tangent at the converged state. Every superconducting body is pinned (its fluxoid
      // fixed): right for a body whose fluxoid is held; for a body with a prescribed net current the solve with the
      // mass also moves the body's lift coefficient, which this estimate leaves out (an approximation there). The
      // solve's iterations are reported with the estimate, not in the solver totals.
      mfem::ParGridFunction du(&fes);
      du = 0.0;
      json gauge_solve;
      // After a proximal gauge-refresh stage the bias that remains is, to first order, the same solve with the last
      // stage's change of u in place of u: K_T du = -M_eps (u_k - u_(k-1)) (the bias before the stage was the source
      // M_eps u's; the stage's fixed point leaves the source M_eps times the bias it removed).
      Timer estimate_timer;
      {
        mfem::Array<int> ess;
        essential(P.body_static, ess);
        cur_body_of = &P.body_static;
        if (P.static_law_finite) {
          NuTensorCoefficient tangent(P.A_lab.get(), P.elem_bh, nu_attr, false, shell, bgp);
          set_nu_mat(&tangent, OperatorTerms::tangent);
          mfem::Vector U(fes.GetTrueVSize()), MU(fes.GetTrueVSize());
          (refresh_change ? *refresh_change : *P.A_lab).GetTrueDofs(U);
          Meps->Mult(U, MU);
          MU.Neg();
          solve(ess, du, MU, &gauge_solve);
          set_nu_mat(nullptr);
        } else {  // no tangent at a state where the law is not finite: no estimate (du = 0)
          gauge_solve = {{"converged", false}, {"skipped", "the law is not finite at the written state (law_not_finite)"}};
        }
      }
      const double estimate_seconds = allmax(estimate_timer.seconds());
      if (!gauge_solve.value("converged", false) && P.static_law_finite)
        pass_warnings.push_back(strcat("the gauge-bias estimate's linear solve did not converge (",
                                  gauge_solve.value("iterations", 0), " AMS-PCG iterations, relative residual ",
                                  gauge_solve.value("relative_residual", 0.0),
                                  "): static.nonlinear.gauge is not reliable (the design's own solves are not affected)"));
      // per serial element: E2 = |B_bg - curl(I_h A_bg)|^2, T2 = |B_tot|^2, BU = curl u . B_bg, BB = |B_bg|^2,
      // D2 = |curl du|^2, V = volume (integrated, reduced); the interpolant of A_bg in every element (the shell's are
      // left out of the sums, but they share DOFs with their neighbours)
      FnVectorCoefficient abg([&](mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip, double v[3]) {
        mfem::Vector x(3);
        T.Transform(ip, x);
        double bb[3];
        P.bg_at(x, bb, v);
      });
      mfem::ParGridFunction Ih(&fes);
      Ih.ProjectCoefficient(abg);
      constexpr int kS = 6;
      std::vector<double> sums(kS * static_cast<size_t>(nser), 0.0);
      {
        mfem::Vector Ci(3), Cu(3), Cd(3);
        for (int e = 0; e < ne; ++e) {
          if (in_shell(e) || is_sc(e)) continue;
          mfem::ElementTransformation* T = pm.GetElementTransformation(e);
          double* sm = &sums[kS * static_cast<size_t>(P.loc2ser[e])];
          for (int q = 0; q < irq.GetNPoints(); ++q) {
            T->SetIntPoint(&irq.IntPoint(q));
            Ih.GetCurl(*T, Ci);
            P.A_lab->GetCurl(*T, Cu);
            du.GetCurl(*T, Cd);
            double bb[3];
            background_at(P, *T, irq.IntPoint(q), bb);
            const double w = irq.IntPoint(q).weight * T->Weight();
            for (int i = 0; i < 3; ++i) {
              sm[0] += w * (bb[i] - Ci(i)) * (bb[i] - Ci(i));
              sm[1] += w * (bb[i] + Cu(i)) * (bb[i] + Cu(i));
              sm[2] += w * Cu(i) * bb[i];
              sm[3] += w * bb[i] * bb[i];
              sm[4] += w * Cd(i) * Cd(i);
            }
            sm[5] += w;
          }
        }
      }
      MPI_Allreduce(MPI_IN_PLACE, sums.data(), static_cast<int>(sums.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
      auto S = [&](int s2, int i) { return sums[kS * static_cast<size_t>(s2) + i]; };
      std::map<std::string, std::array<double, kS>> regsum;
      std::vector<std::string> order;  // the regions met, in serial order
      for (int s2 = 0; s2 < nser; ++s2) {
        if ((shell.attr > 0 && P.ser_attr[s2] == shell.attr) || ser_sc(s2)) continue;
        auto it = regsum.find(ser_region[s2]);
        if (it == regsum.end()) {
          it = regsum.emplace(ser_region[s2], std::array<double, kS>{}).first;
          order.push_back(ser_region[s2]);
        }
        for (int i = 0; i < kS; ++i) it->second[i] += S(s2, i);
      }
      auto rms = [&](const std::string& n) {
        auto it = regsum.find(n);
        return it != regsum.end() && it->second[5] > 0 ? std::sqrt(it->second[1] / it->second[5]) : 0.0;
      };

      // -- not curl-free
      double bref = std::numeric_limits<double>::infinity();
      std::string ref_region;
      for (const std::string& n : named) {
        if (mag_index.count(n) || d.materials.at(d.find_region(n)->material).kind == spec::MaterialKind::Superconductor)
          continue;
        if (rms(n) < bref) bref = rms(n), ref_region = n;
      }
      const bool quiet_named = !ref_region.empty();
      if (!quiet_named)
        for (const MagRegion& m : mag_regions)
          if (rms(m.name) < bref) bref = rms(m.name), ref_region = m.name;
      const json ref_name = ref_region.empty() ? json(nullptr) : json(ref_region);
      json curl_values = json::array(), curl_regions = json::array();
      std::vector<std::string> curl_names;
      for (int k = 0; k < nmag; ++k) {
        FnVectorCoefficient load([&](mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip, double v[3]) {
          v[0] = v[1] = v[2] = 0.0;
          if (mag_of[T.ElementNo] != k) return;
          background_at(P, T, ip, v);
          for (int i = 0; i < 3; ++i) v[i] /= mu0;
        });
        FnVectorCoefficient ephi([&](mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip, double v[3]) {
          v[0] = v[1] = v[2] = 0.0;
          if (mag_of[T.ElementNo] != k) return;
          mfem::Vector x(3);
          T.Transform(ip, x);
          const double r = std::hypot(x(0), x(1));
          if (r > 0) {
            v[0] = -x(1) / r;
            v[1] = x(0) / r;
          }
        });
        mfem::ParLinearForm lf(&fes), lm(&fes);
        auto* lfi = new mfem::VectorFEDomainLFCurlIntegrator(load);
        lfi->SetIntRule(&irq);
        lf.AddDomainIntegrator(lfi);
        auto* lmi = new mfem::VectorFEDomainLFIntegrator(ephi);
        lmi->SetIntRule(&irq);
        lm.AddDomainIntegrator(lmi);
        lf.Assemble();
        lm.Assemble();
        mfem::Vector Ft(fes.GetTrueVSize()), Mt(fes.GetTrueVSize());
        lf.ParallelAssemble(Ft);
        lm.ParallelAssemble(Mt);
        // the DOFs adjacent to an element outside the region, on any rank (as the essential set is marked)
        mfem::Array<int> out(fes.GetVSize()), dofs;
        out = 0;
        for (int e = 0; e < ne; ++e) {
          if (mag_of[e] == k) continue;
          fes.GetElementDofs(e, dofs);
          for (int dd : dofs) out[dd >= 0 ? dd : -1 - dd] = 1;
        }
        fes.Synchronize(out);
        std::vector<char> inner(Ft.Size(), 0);
        for (int i = 0; i < fes.GetVSize(); ++i) {
          if (out[i]) continue;
          const int t = fes.GetLocalTDofNumber(i);
          if (t >= 0) inner[t] = 1;
        }
        for (int i = 0; i < Ft.Size(); ++i)
          if (!inner[i]) Ft(i) = Mt(i) = 0.0;
        const double nf = gnorm(Ft), nm = gnorm(Mt);
        const std::string& name = mag_regions[k].name;
        if (!(nm > 0)) {
          curl_values.push_back({{"region", name}, {"evaluated", false},
                                 {"why", "no shape function lies wholly inside the region (one element across)"}});
          continue;
        }
        double J = nf / nm;
        json Jvec;
        if (!P.bg->legacy()) {
          // a background off the default path has a curl in any direction: the least-squares fit of a uniform current
          // density J_R to the load over the same DOFs, f_i = J_R . m_i with m_i = int phi_i dV (3 x 3 normal equations)
          mfem::Vector Mc[3];
          for (int c = 0; c < 3; ++c) {
            FnVectorCoefficient ec([&, c](mfem::ElementTransformation& T, const mfem::IntegrationPoint&, double v[3]) {
              v[0] = v[1] = v[2] = 0.0;
              if (mag_of[T.ElementNo] == k) v[c] = 1.0;
            });
            mfem::ParLinearForm lc(&fes);
            auto* lci = new mfem::VectorFEDomainLFIntegrator(ec);
            lci->SetIntRule(&irq);
            lc.AddDomainIntegrator(lci);
            lc.Assemble();
            Mc[c].SetSize(fes.GetTrueVSize());
            lc.ParallelAssemble(Mc[c]);
            for (int i = 0; i < Mc[c].Size(); ++i)
              if (!inner[i]) Mc[c](i) = 0.0;
          }
          Eigen::Matrix3d N;
          Eigen::Vector3d rhs;
          for (int a = 0; a < 3; ++a) {
            rhs(a) = gdot(Mc[a], Ft);
            for (int b2 = 0; b2 < 3; ++b2) N(a, b2) = gdot(Mc[a], Mc[b2]);
          }
          const Eigen::Vector3d Jr = N.fullPivLu().solve(rhs);
          J = Jr.norm();
          Jvec = {Jr(0), Jr(1), Jr(2)};
        }
        const double t = area[name] > 0 ? 2.0 * vol[name] / area[name] : 0.0;
        const double K = J * t, field = mu0 * K;
        json v = {{"region", name}, {"evaluated", true}, {"current_density_A_per_m2", J}, {"sheet_current_A_per_m", K},
                  {"field_T", field}, {"reference_field_T", bref}, {"reference_region", ref_name}};
        if (!Jvec.is_null()) v["current_density_vector_A_per_m2"] = Jvec;
        curl_values.push_back(v);
        if (!(field > kThreshold * bref)) continue;
        curl_names.push_back(name);
        v.erase("evaluated");
        curl_regions.push_back(v);
      }
      if (!curl_names.empty())
        pass_findings.push_back(warning_finding(Error(
            strcat("the background field is not curl-free inside the magnetic region", curl_names.size() > 1 ? "s " : " ",
                   quoted_list(curl_names),
                   ": inside magnetic material its curl acts as a current, whose field over the region's thickness "
                   "(a scale, in the details) exceeds 1 % of the reference field ",
                   bref, " T, the RMS field of the region '", ref_region,
                   quiet_named ? "', the quietest named non-magnetic region"
                               : "', a magnetic region: no non-magnetic region is named",
                   ")"),
            "/background",
            std::string("A background must be a vacuum field (curl-free) wherever there is magnetic material: check the "
                        "grid's data, its units and its spacing (the curl of the bicubic flux function is its "
                        "interpolation error, which falls with the spacing).") +
                (quiet_named ? "" : " Name the volume whose field matters (for example a shielded bore) as a region, "
                                    "so that the check compares with its field."),
            model::codes::background_not_curl_free, json{{"regions", curl_regions}}.dump())));

      // -- the patches: the serial elements wholly inside a grid (every residual quadrature point and vertex), and the
      // patch sums of an element and its face neighbours
      std::vector<char> in_grid(nser, 1);
      if (grid_bg) {
        mfem::Vector xq(3);
        mfem::Array<int> vv;
        for (int s2 = 0; s2 < nser; ++s2) {
          P.serial->GetElementVertices(s2, vv);
          for (int v : vv) {
            const double* X = P.serial->GetVertex(v);
            if ((P.bg->legacy() ? P.bg->edge_distance(std::hypot(X[0], X[1]), X[2]) : P.bg->edge_distance(X)) >= 0)
              in_grid[s2] = 0;
          }
          mfem::ElementTransformation* T = P.serial->GetElementTransformation(s2);
          for (int q = 0; q < irq.GetNPoints() && in_grid[s2]; ++q) {
            T->Transform(irq.IntPoint(q), xq);
            if ((P.bg->legacy() ? P.bg->edge_distance(std::hypot(xq(0), xq(1)), xq(2))
                                : P.bg->edge_distance(xq.GetData())) >= 0)
              in_grid[s2] = 0;
          }
        }
      }
      double canc_max = 0;
      int canc_e = -1;
      std::map<std::string, double> canc_by, gauge_patch_by;  // per region: the largest patch value
      std::map<std::string, int> gauge_patch_el;
      {
        const mfem::Table& nb = P.serial->ElementToElementTable();
        for (int s2 = 0; s2 < nser; ++s2) {
          if ((shell.attr > 0 && P.ser_attr[s2] == shell.attr) || ser_sc(s2)) continue;
          double m[kS];
          bool inside = in_grid[s2];
          for (int i = 0; i < kS; ++i) m[i] = S(s2, i);
          // the gauge bias's sums over the patch's elements of the centre's class (magnetic or not): a patch that
          // mixes iron and vacuum would report the iron's bias at a zero of the wall's field under the vacuum's name
          const bool mag_centre = mag_index.count(ser_region[s2]) > 0;
          double g_d2 = S(s2, 4), g_t2 = S(s2, 1);
          const int* row = nb.GetRow(s2);
          for (int j = 0; j < nb.RowSize(s2); ++j) {
            const int n = row[j];
            if ((shell.attr > 0 && P.ser_attr[n] == shell.attr) || ser_sc(n)) continue;
            inside = inside && in_grid[n];
            for (int i = 0; i < kS; ++i) m[i] += S(n, i);
            if ((mag_index.count(ser_region[n]) > 0) == mag_centre) g_d2 += S(n, 4), g_t2 += S(n, 1);
          }
          if (!(m[3] > 0) || !(m[1] > 0) || !(m[1] < 0.25 * m[3])) continue;  // shielded patches only
          const std::string& reg = ser_region[s2];
          // the gauge bias over the shielded patch (its elements of one class)
          const double g = g_t2 > 0 ? std::sqrt(g_d2 / g_t2) : 0.0;
          if (g > gauge_patch_by[reg]) gauge_patch_by[reg] = g, gauge_patch_el[reg] = s2;
          if (!inside) continue;
          const double c = std::clamp(-m[2] / m[3], 0.0, 1.0);
          const double v = c * std::sqrt(m[0] / m[1]);
          double& rv = canc_by[reg];
          rv = std::max(rv, v);
          if (v > canc_max) canc_max = v, canc_e = s2;
        }
      }
      auto place = [&](int s2, json& into) {  // the centre of a serial element: r_m, z_m (about the z axis), location_m
        mfem::Vector xc(3);
        P.serial->GetElementCenter(s2, xc);
        into["r_m"] = std::hypot(xc(0), xc(1));
        into["z_m"] = xc(2);
        into["location_m"] = {xc(0), xc(1), xc(2)};
      };

      // -- cancellation
      json canc = {{"max", canc_max}};
      if (canc_e >= 0) {
        place(canc_e, canc);
        canc["region"] = region_label(ser_region[canc_e]);
      }
      json canc_values = json::array(), canc_regions = json::array();
      for (const std::string& reg : order) {
        if (!canc_by.count(reg)) continue;
        canc_values.push_back({{"region", region_label(reg)}, {"max", canc_by[reg]}});
        if (canc_by[reg] > kThreshold) canc_regions.push_back({{"region", region_label(reg)}, {"relative_error", canc_by[reg]}});
      }
      canc["regions"] = canc_values;
      if (canc_max > kThreshold) {
        json details = {{"max", canc_max}, {"r_m", canc["r_m"]}, {"z_m", canc["z_m"]}, {"location_m", canc["location_m"]},
                        {"region", canc["region"]}, {"regions", canc_regions}};
        pass_findings.push_back(warning_finding(Error(
            strcat("where the reaction cancels the background (a shielded volume), the background's interpolation error "
                   "in the finite-element space, weighted by the cancelled fraction, reaches ", canc_max,
                   " of the total field (near r = ", canc["r_m"].get<double>(), " m, z = ", canc["z_m"].get<double>(),
                   " m, in ", region_text(ser_region[canc_e]),
                   "): the computed field there is a small difference of the background and the reaction, and this is "
                   "a lower estimate of its relative error, not a bound"),
            "/background",
            "Refine the mesh in and around the shielded volume, or raise mesh.order (order 1 elements are not adequate "
            "for the field of a shielded volume); static.background_checks holds the values per region.",
            model::codes::background_cancellation, details.dump())));
      }

      // -- gauge bias: per region over the region, and over its shielded patches
      json gauge_values = json::array();
      double gauge_max = 0;
      std::string gauge_reg;
      int gauge_el = -1;
      for (const std::string& reg : order) {
        const auto& rs = regsum[reg];
        const double over_region = rs[1] > 0 ? std::sqrt(rs[4] / rs[1]) : 0.0;
        const double over_patch = gauge_patch_by.count(reg) ? gauge_patch_by[reg] : 0.0;
        const double v = std::max(over_region, over_patch);
        json row = {{"region", region_label(reg)}, {"max", v}, {"over_region", over_region},
                    {"over_shielded_patches", over_patch}};
        gauge_values.push_back(row);
        if (v > gauge_max) {
          gauge_max = v;
          gauge_reg = reg;
          gauge_el = over_patch >= over_region && gauge_patch_el.count(reg) ? gauge_patch_el[reg] : -1;
        }
      }
      json gauge = {{"kappa", kappa}, {"estimated_relative_bias", P.static_law_finite ? json(gauge_max) : json(nullptr)},
                    {"threshold", kGaugeThreshold},
                    {"method", refresh_change ? "one linear solve with the converged tangent after the last proximal "
                                                "gauge-refresh stage: K_T du = -M_eps (u_k - u_(k-1)), |curl du| / |B_tot|"
                                              : "one linear solve with the converged tangent: K_T du = -M_eps u, |curl du| / |B_tot|"},
                    {"region", gauge_reg.empty() ? json(nullptr) : region_label(gauge_reg)}, {"regions", gauge_values},
                    {"solve", gauge_solve}};
      if (gauge_el >= 0) place(gauge_el, gauge);
      if (refresh_change && refresh_ok && !refresh_stages.empty()) {  // the bias that remains after the last stage
        json& last = refresh_stages.back();
        last["estimated_relative_bias"] = gauge_max;
        last["estimate_seconds"] = estimate_seconds;
        refresh_estimate = gauge_max;
        newton_diag["gauge_refresh"]["stages"] = refresh_stages;
        newton_diag["gauge_refresh"]["gauge_bias_estimate"] = refresh_estimate;
        newton_diag["gauge_bias_estimate"] = refresh_estimate;
      }
      newton_diag["gauge"] = gauge;
      static_json["nonlinear"] = newton_diag;
      const size_t nstages = refresh_stages.size();
      if (gauge_max > kGaugeThreshold) {
        json details = {{"estimated_relative_bias", gauge_max}, {"kappa", kappa}, {"threshold", kGaugeThreshold},
                        {"region", gauge["region"]}};
        for (const char* k : {"r_m", "z_m", "location_m"})
          if (gauge.contains(k)) details[k] = gauge[k];
        if (nstages > 0) details["refresh_stages"] = nstages;
        pass_findings.push_back(warning_finding(Error(
            nstages > 0
                ? strcat("gauge bias: after ", nstages, " proximal gauge-refresh stage(s) the gauge mass of the 3D static "
                         "solve still changes the field by ", gauge_max, " of the total field in ",
                         gauge_reg.empty() ? std::string("no region") : region_text(gauge_reg),
                         " (estimated to first order by one more linear solve; above the threshold ", kGaugeThreshold,
                         "; static.nonlinear.gauge_refresh)")
                : strcat("gauge bias: the gauge mass of the 3D static solve changes the field by ", gauge_max,
                         " of the total field in ", gauge_reg.empty() ? std::string("no region") : region_text(gauge_reg),
                         " (estimated to first order by one more linear solve; above the threshold ", kGaugeThreshold,
                         "): the mass acts as a current where the reaction cancels the background (a shielded volume)"),
            "/background",
            nstages > 0
                ? std::string("Raise solver.static.gauge_refresh (at most 3), or lower AXMP_GAUGE (kappa) if the solve "
                              "stays robust (docs/validation/gauge_bias_3d.md).")
            : sst.gauge_refresh == 0
                ? std::string("solver.static.gauge_refresh 0 forbids the gauge refresh, which removes this bias "
                              "(one stage takes it to the solves' floor; docs/validation/gauge_bias_3d.md): remove the "
                              "key, or lower AXMP_GAUGE (kappa) if the solve stays robust.")
                : std::string("The bias is proportional to AXMP_GAUGE (kappa, default 1e-12): lower it if the solve "
                              "stays robust (docs/validation/gauge_bias_3d.md, docs/validation/ams_robustness.md); it "
                              "also grows with the shielding factor and with the square of the cavity's size over its "
                              "element size."),
            model::codes::static_gauge_bias, details.dump())));
      }
      static_json["background_checks"] = {
          {"threshold", kThreshold},
          {"not_curl_free", {{"reference_field_T", bref},
                             {"reference_region", ref_name},
                             {"reference", quiet_named ? "the smallest RMS |B| of a named non-magnetic region"
                                                       : "the smallest RMS |B| of a magnetic region (no non-magnetic "
                                                         "region is named)"},
                             {"regions", curl_values}}},
          {"cancellation", canc}};

      // another refresh stage? Only after a converged solve, with a gauge mass, while the last stage converged and
      // the bias that remains is above the threshold, up to the cap: automatically (the default: up to 3 stages, the
      // first when the estimate exceeds the threshold), or forced by solver.static.gauge_refresh n > 0 (up to n, the
      // first always); 0 forbids it.
      const int g = sst.gauge_refresh;
      const bool can = newton_result.reason == newton::Reason::converged && kappa > 0 && refresh_ok;
      bool more = false;
      if (can && g > 0)
        more = static_cast<int>(nstages) < g && (nstages == 0 || gauge_max > kGaugeThreshold);
      else if (can && g < 0 && gauge_max > kGaugeThreshold && static_cast<int>(nstages) < kAutoRefreshStages) {
        more = true;
        if (nstages == 0) {
          newton_refresh_max = kAutoRefreshStages;
          refresh_started_by = "automatic: the gauge-bias estimate above its threshold";
        }
      }
      if (more) {
        const json checks_json = static_json["background_checks"];
        refresh_ok = refresh_stage(bodies, ms, b_newton, jb, newton_max, sst.newton_rtol);
        if (!refresh_ok) refresh_estimate = gauge_max;  // u restored: this pass's estimate is the state's
        newton_diagnostics(false);
        static_state();
        if (refresh_ok) continue;
        newton_diag["gauge"] = gauge;  // the restored state's (this pass's) checks
        static_json["nonlinear"] = newton_diag;
        static_json["background_checks"] = checks_json;
      }
      for (auto& w : pass_warnings) warnings.push_back(w);
      for (auto& f : pass_findings) add_finding(std::move(f));
      break;
      }
    }

    // ---- the continuation of an object-form B-H law at the converged state (law_findings.hpp): from the final pass's
    // counts, reduced over the ranks, so every rank reports and decides alike (a solve that did not converge keeps its own reason)
    if (nonlinear && static_json.contains("nonlinear") && static_json["nonlinear"].contains("regions")) {
      law_report::Outcome o = law_report::converged_state(
          d, "3d", law_report::counts_from_record(static_json["nonlinear"]["regions"]));
      for (spec::EmFinding& f : o.findings) {
        warnings.push_back(f.error.code() + ": " + f.error.message());
        spec::append_finding(run_sink, std::move(f));
      }
      if (!o.lead.empty() && P.newton_reason.empty()) {
        P.newton_reason = "law_out_of_range";
        P.law_lead = o.lead;
        static_json["nonlinear"]["reason"] = "law_out_of_range";
      }
    }

    // ---- forces and torques (about the origin) from the static field
    //   windings: F = int J x B dV;  superconductors: the volume ("eggshell") form F = -int T . grad g dV over a vacuum
    //   layer around the body (body_layer.hpp), with the surface integral F = -oint B^2/(2 mu0) n dA (n out of the
    //   body, B on the vacuum side; B . n = 0 there) as the fallback; magnetic materials: below.
    json fw = json::object(), fs = json::object();
    double Fsum[3] = {0, 0, 0};
    auto vec3 = [](const double v[3]) { return json::array({v[0], v[1], v[2]}); };
    mfem::Vector Bq(3), Jq(3), xq(3);
    for (auto& w : d.windings) {
      if (!P.attr_of_region.count(w.region)) continue;
      const int wa = P.attr_of_region.at(w.region);
      double F[3] = {0, 0, 0}, Tq[3] = {0, 0, 0};
      for (int e = 0; e < ne; ++e) {
        if (pm.GetAttribute(e) != wa) continue;
        mfem::ElementTransformation* T = pm.GetElementTransformation(e);
        const auto& ir = mfem::IntRules.Get(pm.GetElementBaseGeometry(e), 2 * P.order + 2);
        for (int q = 0; q < ir.GetNPoints(); ++q) {
          const mfem::IntegrationPoint& ip = ir.IntPoint(q);
          T->SetIntPoint(&ip);
          T->Transform(ip, xq);
          J.Eval(Jq, *T, ip);
          P.A_lab->GetCurl(*T, Bq);
          add_bg(*T, Bq);
          const double wq = ip.weight * T->Weight();
          const double f[3] = {Jq(1) * Bq(2) - Jq(2) * Bq(1), Jq(2) * Bq(0) - Jq(0) * Bq(2), Jq(0) * Bq(1) - Jq(1) * Bq(0)};
          for (int k = 0; k < 3; ++k) F[k] += wq * f[k];
          Tq[0] += wq * (xq(1) * f[2] - xq(2) * f[1]);
          Tq[1] += wq * (xq(2) * f[0] - xq(0) * f[2]);
          Tq[2] += wq * (xq(0) * f[1] - xq(1) * f[0]);
        }
      }
      allsum(F, 3);
      allsum(Tq, 3);
      for (int k = 0; k < 3; ++k) Fsum[k] += F[k];
      fw[w.name.empty() ? w.region : w.name] = {{"F_N", vec3(F)}, {"torque_Nm", vec3(Tq)}};
    }
    // On the gathered serial view (every rank, no shared faces): the superconducting bodies, then the magnetic
    // materials.
    mfem::ParMesh& vm = P.vmesh();
    const mfem::ParGridFunction& vA = *P.vA_lab();
    const std::vector<int>& vbs = P.vbody_static();
    // Volume ("eggshell") form (docs/physics/forces.md): F = -int T . grad g dV, T = (B B^T - |B|^2/2 I)/mu0, with g
    // the layer cutoff of body_layer.hpp interpolated in H1 of the field's order: 1 on the body's DOFs, 0 on the DOFs
    // of every other source of stress (windings, magnetic material, the other superconducting bodies, the open-boundary
    // shell, the outer boundary). It holds for the exact field whatever g is, so only the field's error enters,
    // through a smooth functional that converges at the energy rate, and the field at the body's faces and edges
    // (singular at edges, and at every edge of a faceted surface) is never sampled. The surface integral is kept as
    // F_surface_N and reported when the body touches another source of stress.
    std::set<std::string> winding_regions;
    for (auto& w : d.windings) winding_regions.insert(w.region);
    const int nve = vm.GetNE(), nvf = vm.GetNumFaces();
    mfem::H1_FECollection gfec(P.order, 3);
    mfem::FiniteElementSpace gfes(&vm, &gfec);
    const int ngd = gfes.GetNDofs();
    // elements whose stress is not that of the vacuum field (besides the superconducting bodies themselves)
    std::vector<char> source(nve, 0);
    for (int e = 0; e < nve; ++e) {
      const spec::Material* mt = ser_mat[e];
      source[e] = winding_regions.count(ser_region[e]) || mt->kind == spec::MaterialKind::Iron ||
                  (mt->kind == spec::MaterialKind::Linear && mt->mu_r != 1.0) ||
                  (shell.attr > 0 && P.ser_attr[e] == shell.attr);
    }
    // the edge of a grid background (the tabulated field is cut there: a current sheet and a sheet of div B) is an
    // obstacle too: the elements it crosses get g = 0 and the layer thins towards them
    std::vector<char> grid_edge(nve, 0);
    if (P.bg && P.bg->active()) {
      mfem::Array<int> ev;
      for (int e = 0; e < nve; ++e) {
        vm.GetElementVertices(e, ev);
        double lo = std::numeric_limits<double>::infinity(), hi = -lo;
        for (int v : ev) {
          const double* x = vm.GetVertex(v);
          const double ed =
              P.bg->legacy() ? P.bg->edge_distance(std::hypot(x[0], x[1]), x[2]) : P.bg->edge_distance(x);
          lo = std::min(lo, ed);
          hi = std::max(hi, ed);
        }
        if (lo <= 0 && hi >= 0) grid_edge[e] = 1;
      }
    }
    // a background loop's wire is a current where the identity needs div T = 0: the elements within one diameter of
    // it are obstacles too. A point dipole lies outside the domain sphere (background.dipole_in_domain), but its field
    // changes by orders of magnitude across an air element that reaches near it, which the layer's quadrature does not
    // integrate (a layer element bridging from the body to the domain sphere next to the dipole: force errors of 3 %
    // to 20 % with no finding): an element with a vertex nearer to a dipole than a fraction of its own diameter is an
    // obstacle as well (docs/physics/forces.md, "Limits")
    std::vector<char> wire_near(nve, 0), dipole_near(nve, 0);
    if (P.bg && !P.bg->legacy()) {
      std::vector<int> loops, dipoles;
      for (int k = 0; k < P.bg->n_terms(); ++k) {
        if (P.bg->kind(k) == "loop") loops.push_back(k);
        if (P.bg->kind(k) == "dipole") dipoles.push_back(k);
      }
      mfem::Array<int> ev;
      for (int e = 0; e < nve && !(loops.empty() && dipoles.empty()); ++e) {
        vm.GetElementVertices(e, ev);
        double h = 0, dmin = std::numeric_limits<double>::infinity(), ddip = dmin;
        for (int i = 0; i < ev.Size(); ++i) {
          const double* a = vm.GetVertex(ev[i]);
          for (int k : loops) dmin = std::min(dmin, P.bg->term_source_distance(k, a));
          for (int k : dipoles) ddip = std::min(ddip, P.bg->term_source_distance(k, a));
          for (int j = i + 1; j < ev.Size(); ++j) {
            const double* b = vm.GetVertex(ev[j]);
            h = std::max(h, std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                                      (a[2] - b[2]) * (a[2] - b[2])));
          }
        }
        if (dmin < h) grid_edge[e] = wire_near[e] = 1;
        else if (ddip < bgsrc::kDipoleObstacleRatio * h) grid_edge[e] = dipole_near[e] = 1;
      }
    }
    const std::vector<char> region_source = source;
    // (a superconducting body that the edge crosses is not an obstacle to itself: the vacuum elements next to it
    // that the edge crosses are, which is what makes it fall back)
    for (int e = 0; e < nve; ++e) source[e] = source[e] || (grid_edge[e] && vbs[e] < 0);
    std::vector<int> fe1(nvf), fe2(nvf);
    for (int f = 0; f < nvf; ++f) vm.GetFaceElements(f, &fe1[f], &fe2[f]);
    const int nsub = vm.GetNodes() ? 2 : 1;  // straight pieces per curved face edge, for the distances
    auto pieces = [&](int f, SurfaceDistance& sd, const double* box) {  // box: lo xyz, hi xyz (or null)
      mfem::ElementTransformation* T = vm.GetFaceTransformation(f);
      const bool quad = vm.GetFaceGeometry(f) == mfem::Geometry::SQUARE;
      mfem::IntegrationPoint ip;
      mfem::Vector x(3);
      std::vector<std::array<double, 3>> pts((nsub + 1) * (nsub + 1));
      double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
      for (int i = 0; i <= nsub; ++i)
        for (int j = 0; j <= nsub; ++j) {
          if (!quad && i + j > nsub) continue;
          ip.Set2(double(i) / nsub, double(j) / nsub);
          T->Transform(ip, x);
          pts[i * (nsub + 1) + j] = {x(0), x(1), x(2)};
          for (int c = 0; c < 3; ++c) lo[c] = std::min(lo[c], x(c)), hi[c] = std::max(hi[c], x(c));
        }
      if (box && (hi[0] < box[0] || hi[1] < box[1] || hi[2] < box[2] || lo[0] > box[3] || lo[1] > box[4] ||
                  lo[2] > box[5]))
        return;
      auto P3 = [&](int i, int j) { return pts[i * (nsub + 1) + j].data(); };
      for (int i = 0; i < nsub; ++i)
        for (int j = 0; j < nsub; ++j) {
          if (quad) {
            sd.add(P3(i, j), P3(i + 1, j), P3(i + 1, j + 1));
            sd.add(P3(i, j), P3(i + 1, j + 1), P3(i, j + 1));
          } else if (i + j < nsub) {
            sd.add(P3(i, j), P3(i + 1, j), P3(i, j + 1));
            if (i + j + 2 <= nsub) sd.add(P3(i + 1, j), P3(i + 1, j + 1), P3(i, j + 1));
          }
        }
    };
    // The layer force and torque of one body (in_body: its elements; obstacle: the elements whose stress is not the
    // vacuum field's, the body's own excluded); `touches` names an obstacle that shares a DOF with the body, and
    // then there is no layer (delta = 0).
    struct LayerForce {
      std::array<double, 6> F = {0, 0, 0, 0, 0, 0};
      double delta = 0;
      std::string touches;
      std::set<std::string> touched;  // every obstacle that shares a DOF with the body
      double min_elements = 0, min_squeezed_elements = 0;  // the thinnest local layer, in element heights (as in 2D)
      double min_squeezed_sc = 0;  // the same next to a superconductor (the body is one, or the nearest obstacle)
    };
    auto layer_force = [&](const std::function<bool(int)>& in_body, const std::function<bool(int)>& obstacle,
                           bool body_sc) {
      LayerForce out;
      mfem::Array<int> dofs;
      std::vector<char> cls(ngd, 0);  // 1: on the body (g = 1), 2: on an obstacle (g = 0)
      SurfaceDistance bsurf(3), osurf(3), osurf_sc(3);  // osurf_sc: the superconducting obstacles' faces only
      for (int e = 0; e < nve; ++e) {
        if (!in_body(e)) continue;
        gfes.GetElementDofs(e, dofs);
        for (int i : dofs) cls[i] = 1;
      }
      for (int f = 0; f < nvf; ++f)
        if (fe2[f] >= 0 && in_body(fe1[f]) != in_body(fe2[f])) pieces(f, bsurf, nullptr);
      if (bsurf.size() == 0) return out;
      bsurf.build();
      const double dmax = kLayerFraction * bsurf.diameter(), reach = dmax / kLayerObstacleRatio;
      const double box[6] = {bsurf.lo(0) - 2 * reach, bsurf.lo(1) - 2 * reach, bsurf.lo(2) - 2 * reach,
                             bsurf.hi(0) + 2 * reach, bsurf.hi(1) + 2 * reach, bsurf.hi(2) + 2 * reach};
      auto mark = [&](const mfem::Array<int>& dd, int e) {
        for (int i : dd) {
          if (cls[i] == 1) {
            const std::string what =
                e < 0 ? std::string("the outer boundary of the domain")
                : (grid_edge[e] && !region_source[e] && vbs[e] < 0)
                    ? std::string(wire_near[e]     ? "the wire of a background loop"
                                  : dipole_near[e] ? "the neighbourhood of a background dipole"
                                                   : "the edge of the background grid")
                    : "region '" + ser_region[e] + "'";
            if (out.touches.empty()) out.touches = what;
            out.touched.insert(what);
          } else {
            cls[i] = 2;
          }
        }
      };
      for (int e = 0; e < nve; ++e) {
        if (!obstacle(e)) continue;
        gfes.GetElementDofs(e, dofs);
        mark(dofs, e);
      }
      for (int f = 0; f < nvf; ++f) {
        const int e1 = fe1[f], e2 = fe2[f];
        int who = -2;  // -1: the outer boundary; >= 0: the obstacle element
        if (e2 < 0) who = -1;
        else if (obstacle(e1) != obstacle(e2)) who = obstacle(e1) ? e1 : e2;
        if (who == -2) continue;
        gfes.GetFaceDofs(f, dofs);
        mark(dofs, who);
        pieces(f, osurf, box);
        if (who >= 0 && vbs[who] >= 0) pieces(f, osurf_sc, box);
      }
      if (!out.touches.empty()) return out;
      osurf.build();
      if (osurf_sc.size() > 0) osurf_sc.build();
      // the local layer thickness min(delta_max, ratio d_obstacle) at the centroid of each face of the body, in heights
      // of the vacuum element there (3 volume / face area); below about two the layer's g is under-resolved
      {
        double mn = std::numeric_limits<double>::infinity(), mns = mn, mnsc = mn;
        mfem::Array<int> fv;
        for (int f = 0; f < nvf; ++f) {
          const int e1 = fe1[f], e2 = fe2[f];
          if (e2 < 0 || in_body(e1) == in_body(e2)) continue;
          const int ev = in_body(e1) ? e2 : e1;
          vm.GetFaceVertices(f, fv);
          if (fv.Size() < 3) continue;
          const double* a = vm.GetVertex(fv[0]);
          const double* b = vm.GetVertex(fv[1]);
          const double* c = vm.GetVertex(fv[2]);
          const double u1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, u2[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
          const double cr[3] = {u1[1] * u2[2] - u1[2] * u2[1], u1[2] * u2[0] - u1[0] * u2[2],
                                u1[0] * u2[1] - u1[1] * u2[0]};
          const double area = 0.5 * std::sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]) * (fv.Size() == 4 ? 2 : 1);
          if (!(area > 0)) continue;
          double x[3] = {0, 0, 0};
          for (int k = 0; k < fv.Size(); ++k)
            for (int d3 = 0; d3 < 3; ++d3) x[d3] += vm.GetVertex(fv[k])[d3] / fv.Size();
          const double d_o = osurf(x, reach);
          const double delta = std::min(dmax, kLayerObstacleRatio * d_o);
          const double el = delta / (3.0 * vm.GetElementVolume(ev) / area);
          mn = std::min(mn, el);
          if (delta < dmax) {
            mns = std::min(mns, el);
            if (body_sc || (osurf_sc.size() > 0 && osurf_sc(x, reach) <= d_o * (1 + 1e-9))) mnsc = std::min(mnsc, el);
          }
        }
        out.min_elements = std::isfinite(mn) ? mn : 0.0;
        out.min_squeezed_elements = std::isfinite(mns) ? mns : 0.0;
        out.min_squeezed_sc = std::isfinite(mnsc) ? mnsc : 0.0;
      }
      // g at the DOFs near the body: physical node positions element by element (serial: the transformations are
      // shared objects), then the distances in parallel
      std::vector<int> qi;
      std::vector<std::array<double, 3>> qx;
      std::vector<char> seen(ngd, 0);
      mfem::Vector xq(3);
      mfem::Array<int> vv;
      for (int e = 0; e < nve; ++e) {
        if (in_body(e) || obstacle(e)) continue;
        vm.GetElementVertices(e, vv);
        bool near = false;
        for (int v : vv) {
          const double* p = vm.GetVertex(v);
          bool in = true;
          for (int c = 0; c < 3; ++c) in = in && p[c] > bsurf.lo(c) - 2 * dmax && p[c] < bsurf.hi(c) + 2 * dmax;
          near = near || in;
        }
        if (!near) continue;
        gfes.GetElementDofs(e, dofs);
        const mfem::IntegrationRule& nodes = gfes.GetFE(e)->GetNodes();
        mfem::ElementTransformation* T = vm.GetElementTransformation(e);
        for (int k = 0; k < dofs.Size(); ++k) {
          const int i = dofs[k];
          if (cls[i] != 0 || seen[i]) continue;
          seen[i] = 1;
          T->Transform(nodes.IntPoint(k), xq);
          qi.push_back(i);
          qx.push_back({xq(0), xq(1), xq(2)});
        }
      }
      mfem::GridFunction g(&gfes);
      g = 0.0;
      for (int i = 0; i < ngd; ++i)
        if (cls[i] == 1) g(i) = 1.0;
      const int nq = static_cast<int>(qi.size());
#pragma omp parallel for schedule(static)
      for (int k = 0; k < nq; ++k) {
        const double db = bsurf(qx[k].data(), dmax);
        if (db < dmax) g(qi[k]) = layer_cutoff(db, osurf(qx[k].data(), reach), dmax, kLayerObstacleRatio);
      }
      const auto& irv = mfem::IntRules.Get(mfem::Geometry::TETRAHEDRON, 2 * P.order + 2);
      mfem::Vector gg(3), xv(3), Bv(3), Br(3), Bb(3);
      auto& acc = out.F;
      // Off the default path the background's own stress is left out of the integrand: its integral over the layer is
      // zero for a field that is a vacuum field in the body and the layer (the elements around a loop's wire are
      // obstacles), while near a dipole just outside the domain it grows as 1/r^6 and its quadrature error swamped the
      // force (a mu_r 10 sphere, 4 mm elements, 0.03 m from the dipole: -1400 %; docs/physics/forces.md, "Limits").
      // The integrand is then T(B_r + B_bg) - T(B_bg), written without the cancellation.
      const bool self_free = P.bg && !P.bg->legacy();
      for (int e = 0; e < nve; ++e) {
        if (in_body(e) || obstacle(e)) continue;
        gfes.GetElementDofs(e, dofs);
        bool flat = true;
        for (int k = 1; k < dofs.Size(); ++k) flat = flat && g(dofs[k]) == g(dofs[0]);
        if (flat) continue;  // grad g = 0
        mfem::ElementTransformation* T = vm.GetElementTransformation(e);
        const auto& ir = vm.GetElementGeometry(e) == mfem::Geometry::TETRAHEDRON
                             ? irv : mfem::IntRules.Get(vm.GetElementGeometry(e), 2 * P.order + 2);
        for (int q = 0; q < ir.GetNPoints(); ++q) {
          const mfem::IntegrationPoint& ip = ir.IntPoint(q);
          T->SetIntPoint(&ip);
          T->Transform(ip, xv);
          vA.GetCurl(*T, Bv);
          g.GetGradient(*T, gg);
          const double wq = ip.weight * T->Weight();
          double fq[3];
          if (self_free) {
            Br = Bv;
            Bb = 0.0;
            add_bg(*T, Bb);
            Bv += Bb;
            const double bvg = Bv * gg, brg = Br * gg, rb = Br * Bv + Br * Bb;  // |B|^2 - |B_bg|^2 = B_r . (B + B_bg)
            for (int c = 0; c < 3; ++c) fq[c] = -(Br(c) * bvg + Bb(c) * brg - 0.5 * rb * gg(c)) / mu0 * wq;
          } else {
            add_bg(*T, Bv);
            const double b2 = Bv * Bv, bg = Bv * gg;
            for (int c = 0; c < 3; ++c) fq[c] = -(Bv(c) * bg - 0.5 * b2 * gg(c)) / mu0 * wq;
          }
          for (int c = 0; c < 3; ++c) acc[c] += fq[c];
          acc[3] += xv(1) * fq[2] - xv(2) * fq[1];
          acc[4] += xv(2) * fq[0] - xv(0) * fq[2];
          acc[5] += xv(0) * fq[1] - xv(1) * fq[0];
        }
      }
      out.delta = dmax;
      return out;
    };
    // a coded warning, in `warnings` (as "code: message") and in the findings
    auto coded_warning3 = [&](spec::EmFinding f) {
      warnings.push_back(f.error.code() + ": " + f.error.message());
      spec::append_finding(run_sink, std::move(f));
    };
    // a volume form whose layer an obstacle squeezes: a warning below one element next to a superconductor, a finding
    // of kind info below two otherwise (as in the axisymmetric engine)
    auto layer_squeezed = [&](const std::string& body, const LayerForce& l) {
      const bool warn = l.min_squeezed_sc > 0 && l.min_squeezed_sc < 1.0;
      if (!warn && !(l.min_squeezed_elements > 0 && l.min_squeezed_elements < 2.0)) return;
      const double el = warn ? l.min_squeezed_sc : l.min_squeezed_elements;
      spec::EmFinding f{warn ? spec::EmFinding::Kind::warning : spec::EmFinding::Kind::info,
                        Error(warn ? strcat("the vacuum layer of the volume-form force on ", body, " is squeezed to ", el,
                                            " element heights next to a superconductor (below 1: the layer's cutoff is "
                                            "not resolved there, and the force's error reached several percent in the "
                                            "tests)")
                                   : strcat("the vacuum layer of the volume-form force on ", body, " is squeezed by an "
                                            "obstacle to ", el, " element heights somewhere (below 2, the layer's cutoff "
                                            "is under-resolved there; next to iron or a winding this cost about 1e-4 of "
                                            "the force in the tests)"),
                              "/mesh", "Refine the mesh between the body and the obstacle, or leave a wider gap.",
                              model::codes::forces_layer_squeezed,
                              json{{"body", body}, {"layer_min_elements", el}, {"superconductor", warn}}.dump())};
      if (warn) coded_warning3(std::move(f));
      else spec::append_finding(run_sink, std::move(f));
    };
    // superconductors: the surface integral F = -oint B^2/(2 mu0) n dA (n out of the body, B on the vacuum side;
    // B . n = 0 there) as the fallback, the layer's volume form where it applies
    if (!bodies.empty()) {
      std::vector<std::array<double, 6>> FT(bodies.size(), {0, 0, 0, 0, 0, 0});
      const auto& irf = mfem::IntRules.Get(mfem::Geometry::TRIANGLE, 2 * P.order + 2);
      mfem::Vector nor(3), xf(3);
      for (int f = 0; f < vm.GetNumFaces(); ++f) {
        int e1, e2;
        vm.GetFaceElements(f, &e1, &e2);
        if (e1 < 0 || e2 < 0) continue;
        const int b1 = vbs[e1], b2 = vbs[e2];
        if ((b1 >= 0) == (b2 >= 0)) continue;
        const int bi = b1 >= 0 ? b1 : b2, ev = b1 >= 0 ? e2 : e1, side = b1 >= 0 ? 2 : 1;
        const double sgn = b1 >= 0 ? 1.0 : -1.0;  // CalcOrtho points from element 1 to element 2
        mfem::FaceElementTransformations* FTr = vm.GetFaceElementTransformations(f);
        for (int q = 0; q < irf.GetNPoints(); ++q) {
          const mfem::IntegrationPoint& ip = irf.IntPoint(q);
          FTr->SetAllIntPoints(&ip);
          mfem::CalcOrtho(FTr->Jacobian(), nor);
          FTr->Transform(ip, xf);
          const mfem::IntegrationPoint eip = side == 1 ? FTr->GetElement1IntPoint() : FTr->GetElement2IntPoint();
          const double n3[3] = {sgn * nor(0), sgn * nor(1), sgn * nor(2)}, x3[3] = {xf(0), xf(1), xf(2)};
          mfem::ElementTransformation* Te = vm.GetElementTransformation(ev);
          Te->SetIntPoint(&eip);
          vA.GetCurl(*Te, Bq);
          add_bg(*Te, Bq);
          // on a face shared with magnetic material the stress of a vanishing vacuum gap, mu0 |H_t|^2/2 (B.n = 0, H_t
          // continuous), with H from the material's law or mu_r, not |B|^2/(2 mu0) of the material's own field
          double pr = (Bq * Bq) / (2 * mu0) * ip.weight;
          const spec::Material* nm = ser_mat[ev];
          if (nm->kind == spec::MaterialKind::Iron || (nm->kind == spec::MaterialKind::Linear && nm->mu_r != 1.0)) {
            const double nu = nm->kind == spec::MaterialKind::Iron
                                  ? bh_of.at(d.find_region(ser_region[ev])->material)->nu(Bq.Norml2())
                                  : 1.0 / (mu0 * nm->mu_r);
            const double b3[3] = {Bq(0), Bq(1), Bq(2)};
            pr = magnetic::gap_pressure(b3, nu, n3) * ip.weight;
          }
          const double fq[3] = {-pr * n3[0], -pr * n3[1], -pr * n3[2]};
          for (int k = 0; k < 3; ++k) FT[bi][k] += fq[k];
          FT[bi][3] += x3[1] * fq[2] - x3[2] * fq[1];
          FT[bi][4] += x3[2] * fq[0] - x3[0] * fq[2];
          FT[bi][5] += x3[0] * fq[1] - x3[1] * fq[0];
        }
      }
      std::vector<std::array<double, 6>> FV(bodies.size(), {0, 0, 0, 0, 0, 0});
      std::vector<double> layer(bodies.size(), 0.0);
      std::vector<std::string> touches(bodies.size());
      std::vector<LayerForce> sc_lf(bodies.size());
      for (size_t bi = 0; bi < bodies.size(); ++bi) {
        const int b = static_cast<int>(bi);
        const LayerForce lf = layer_force([&](int e) { return vbs[e] == b; },
                                          [&](int e) { return e >= 0 && (source[e] || (vbs[e] >= 0 && vbs[e] != b)); },
                                          true);
        FV[bi] = lf.F;
        layer[bi] = lf.delta;
        touches[bi] = lf.touches;
        sc_lf[bi] = lf;
      }
      for (size_t bi = 0; bi < bodies.size(); ++bi) {
        const bool vol = layer[bi] > 0;
        const auto& a = vol ? FV[bi] : FT[bi];
        const double F[3] = {a[0], a[1], a[2]}, Tq[3] = {a[3], a[4], a[5]};
        const double Fs[3] = {FT[bi][0], FT[bi][1], FT[bi][2]};
        for (int k = 0; k < 3; ++k) Fsum[k] += F[k];
        const std::string& name = bodies[bi].names.front();
        json& jb = fs[name];
        jb = {{"F_N", vec3(F)}, {"torque_Nm", vec3(Tq)}, {"F_surface_N", vec3(Fs)},
              {"method", vol ? "volume (eggshell) Maxwell stress" : "surface Maxwell stress"}};
        if (bodies[bi].names.size() > 1) jb["regions"] = bodies[bi].names;
        if (vol) {
          jb["layer_thickness_m"] = layer[bi];
          jb["layer_min_elements"] = sc_lf[bi].min_elements;
          layer_squeezed("superconducting body '" + name + "'", sc_lf[bi]);
        } else if (!touches[bi].empty())
          warnings.push_back("superconducting body '" + name + "' touches " + touches[bi] +
                             ": no vacuum layer separates them, so its force is the surface integral of the magnetic "
                             "pressure, which samples the field at the body's surface and its edges and need not converge "
                             "under refinement (on faces shared with magnetic material it takes mu0 |H_t|^2/2, the stress "
                             "of a vanishing vacuum gap, but not the stress that stays at the edge of the contact as such "
                             "a gap closes, so it is not the force through a closing gap either). The volume form needs a "
                             "vacuum layer around the body (docs/physics/forces.md)." +
                             std::string(bgsrc::touches_dipole(touches[bi]) ? bgsrc::kDipoleLayerRemedy : ""));
      }
    }
    // Magnetic materials (iron, linear with mu_r != 1), one body per region: on the faces whose other side is not
    // magnetic, the Maxwell stress of that side's field (on a face shared with a superconductor, the stress of a
    // vanishing vacuum gap there, -(mu0 |H_t|^2 / 2) n with H_t from the body); on the faces shared with another
    // magnetic region (a contact), the virtual-gap traction (magnetic_kernels.hpp face_traction; docs/physics/forces.md,
    // "Bodies in contact"). An isolated body reports a volume form instead, with the surface integral as F_surface_N:
    // F = -int T . grad g dV over the vacuum elements that share a vertex with the body, g the P1 function that is 1 on
    // the body's vertices and 0 elsewhere (one element of layer: on the meshes we test it is closer than the smooth
    // layer below, which is kept for a body whose one-element layer meets something that is not vacuum).
    json fm = json::object();
    json jclusters = json::array();
    {
      auto magnetic = [&](int s2) {
        return ser_mat[s2]->kind == spec::MaterialKind::Iron ||
               (ser_mat[s2]->kind == spec::MaterialKind::Linear && ser_mat[s2]->mu_r != 1.0);
      };
      auto view_nu = [&](int e, double B) {  // the secant reluctivity of a magnetic element of the view at |B|
        return ser_mat[e]->kind == spec::MaterialKind::Iron ? bh_of.at(d.find_region(ser_region[e])->material)->nu(B)
                                                            : 1.0 / (mu0 * ser_mat[e]->mu_r);
      };
      struct ContactPart {
        std::array<double, 6> F = {0, 0, 0, 0, 0, 0};
        double Fb[3] = {0, 0, 0}, Fo[3] = {0, 0, 0};  // with the body's H_t, with the neighbour's
        double area = 0, jump2 = 0, hg2 = 0;
      };
      std::map<std::string, std::array<double, 6>> FTm;                        // the surface form, contacts included
      std::map<std::string, std::map<std::string, ContactPart>> contacts;       // body -> neighbour -> its part
      const auto& irf = mfem::IntRules.Get(mfem::Geometry::TRIANGLE, 2 * P.order + 2);
      mfem::Vector nor(3), xf(3), Bo(3), Bb(3);
      for (int f = 0; f < nvf; ++f) {
        const int e1 = fe1[f], e2 = fe2[f];
        if (e1 < 0 || e2 < 0) continue;
        const bool m1 = magnetic(e1), m2 = magnetic(e2);
        if (!m1 && !m2) continue;
        if (m1 && m2 && ser_region[e1] == ser_region[e2]) continue;
        for (int side = 1; side <= 2; ++side) {  // each magnetic side is a body
          const int em = side == 1 ? e1 : e2, ev = side == 1 ? e2 : e1;
          if (!magnetic(em)) continue;
          if (shell.attr > 0 && P.ser_attr[ev] == shell.attr) continue;
          const int kind = magnetic(ev) ? 1 : ser_mat[ev]->kind == spec::MaterialKind::Superconductor ? 2 : 0;
          const double sgn = side == 1 ? 1.0 : -1.0;  // CalcOrtho points from element 1 to element 2
          auto& acc = FTm[ser_region[em]];
          ContactPart* cp = kind == 1 ? &contacts[ser_region[em]][ser_region[ev]] : nullptr;
          mfem::FaceElementTransformations* FTr = vm.GetFaceElementTransformations(f);
          for (int q = 0; q < irf.GetNPoints(); ++q) {
            const mfem::IntegrationPoint& ip = irf.IntPoint(q);
            FTr->SetAllIntPoints(&ip);
            mfem::CalcOrtho(FTr->Jacobian(), nor);
            FTr->Transform(ip, xf);
            const mfem::IntegrationPoint eipv = side == 2 ? FTr->GetElement1IntPoint() : FTr->GetElement2IntPoint();
            const mfem::IntegrationPoint eipm = side == 1 ? FTr->GetElement1IntPoint() : FTr->GetElement2IntPoint();
            mfem::ElementTransformation* Te = vm.GetElementTransformation(ev);
            Te->SetIntPoint(&eipv);
            vA.GetCurl(*Te, Bo);
            add_bg(*Te, Bo);
            const double n3[3] = {sgn * nor(0), sgn * nor(1), sgn * nor(2)};
            const double bo[3] = {Bo(0), Bo(1), Bo(2)};
            double bb[3] = {0, 0, 0}, nub = 0, nuo = 0;
            if (kind != 0) {
              mfem::ElementTransformation* Tm = vm.GetElementTransformation(em);
              Tm->SetIntPoint(&eipm);
              vA.GetCurl(*Tm, Bb);
              add_bg(*Tm, Bb);
              for (int k = 0; k < 3; ++k) bb[k] = Bb(k);
              nub = view_nu(em, Bb.Norml2());
              if (kind == 1) nuo = view_nu(ev, Bo.Norml2());
            }
            const magnetic::FaceTraction t = magnetic::face_traction(kind, bb, bo, nub, nuo, n3);
            double fq[3];
            for (int k = 0; k < 3; ++k) fq[k] = t.t[k] * ip.weight;
            const double tq[3] = {xf(1) * fq[2] - xf(2) * fq[1], xf(2) * fq[0] - xf(0) * fq[2],
                                  xf(0) * fq[1] - xf(1) * fq[0]};
            for (int k = 0; k < 3; ++k) acc[k] += fq[k];
            for (int k = 0; k < 3; ++k) acc[3 + k] += tq[k];
            if (cp) {
              const double dA = nor.Norml2() * ip.weight;
              for (int k = 0; k < 3; ++k) {
                cp->F[k] += fq[k], cp->F[3 + k] += tq[k];
                cp->Fb[k] += t.t_b[k] * ip.weight, cp->Fo[k] += t.t_o[k] * ip.weight;
              }
              cp->area += dA;
              cp->jump2 += t.Ht_jump2 * dA;
              cp->hg2 += t.Hg2 * dA;
            }
          }
        }
      }
      // clusters: the superconducting bodies and magnetic bodies (not windings) joined by shared faces
      std::vector<std::string> mregs;  // the magnetic bodies, by region
      for (auto& [name, a0] : FTm) mregs.push_back(name);
      const int nsb = static_cast<int>(bodies.size());
      auto key_of = [&](int e) {  // -1: no body; [0, nsb): a superconducting body; then the magnetic bodies
        if (e < 0) return -1;
        if (vbs[e] >= 0) return vbs[e];
        if (!magnetic(e) || winding_regions.count(ser_region[e])) return -1;
        const auto it = std::lower_bound(mregs.begin(), mregs.end(), ser_region[e]);
        return it != mregs.end() && *it == ser_region[e] ? nsb + static_cast<int>(it - mregs.begin()) : -1;
      };
      std::vector<int> ek(nve);
      for (int e = 0; e < nve; ++e) ek[e] = key_of(e);
      const int nk = nsb + static_cast<int>(mregs.size());
      std::vector<int> par(nk);
      for (int k = 0; k < nk; ++k) par[k] = k;
      std::function<int(int)> root = [&](int k) { return par[k] == k ? k : par[k] = root(par[k]); };
      for (int f = 0; f < nvf; ++f) {
        const int e1 = fe1[f], e2 = fe2[f];
        if (e1 < 0 || e2 < 0 || ek[e1] < 0 || ek[e2] < 0 || ek[e1] == ek[e2]) continue;
        par[root(ek[e1])] = root(ek[e2]);
      }
      std::map<int, std::vector<int>> members;
      for (int k = 0; k < nk; ++k) members[root(k)].push_back(k);
      std::vector<int> cluster_of(nk, -1);
      std::vector<std::vector<int>> cl;
      for (auto& [r, ks] : members)
        if (ks.size() > 1) {
          for (int k : ks) cluster_of[k] = static_cast<int>(cl.size());
          cl.push_back(ks);
        }
      auto key_name = [&](int k) { return k < nsb ? bodies[k].names.front() : mregs[k - nsb]; };
      // the one-element (P1) layer of each magnetic body: the elements that share a vertex with it; a body whose
      // layer element is not vacuum-like (a winding, a superconductor, another magnetic body, the shell, the edge of
      // a grid background) or not a tetrahedron goes to the smooth layer
      std::map<std::string, std::array<double, 6>> FTegg;
      std::set<std::string> egg_bad;
      {
        std::vector<std::vector<std::string>> vreg(vm.GetNV());
        mfem::Array<int> vv;
        for (int e = 0; e < nve; ++e) {
          if (!magnetic(e)) continue;
          vm.GetElementVertices(e, vv);
          for (int v : vv)
            if (std::find(vreg[v].begin(), vreg[v].end(), ser_region[e]) == vreg[v].end()) vreg[v].push_back(ser_region[e]);
        }
        mfem::H1_TetrahedronElement p1(1);
        mfem::DenseMatrix dsh(4, 3);
        mfem::Vector xq(3), bq0(3);
        for (int e = 0; e < nve; ++e) {
          if (magnetic(e)) continue;
          vm.GetElementVertices(e, vv);
          std::set<std::string> touched;
          for (int v : vv)
            for (auto& r : vreg[v]) touched.insert(r);
          if (touched.empty()) continue;
          const bool vacuum_layer = !source[e] && vbs[e] < 0 && vm.GetElementGeometry(e) == mfem::Geometry::TETRAHEDRON;
          if (!vacuum_layer || touched.size() > 1) {
            for (auto& r : touched) egg_bad.insert(r);
            continue;
          }
          const std::string& reg = *touched.begin();
          auto& acc = FTegg[reg];
          mfem::ElementTransformation* T = vm.GetElementTransformation(e);
          const auto& ir = mfem::IntRules.Get(mfem::Geometry::TETRAHEDRON, 2 * P.order + 2);
          for (int q = 0; q < ir.GetNPoints(); ++q) {
            const mfem::IntegrationPoint& ip = ir.IntPoint(q);
            T->SetIntPoint(&ip);
            T->Transform(ip, xq);
            p1.CalcPhysDShape(*T, dsh);
            double gg[3] = {0, 0, 0};
            for (int k = 0; k < 4; ++k) {
              const bool in = std::find(vreg[vv[k]].begin(), vreg[vv[k]].end(), reg) != vreg[vv[k]].end();
              if (!in) continue;
              for (int c = 0; c < 3; ++c) gg[c] += dsh(k, c);
            }
            vA.GetCurl(*T, Bq);
            const double wq = ip.weight * T->Weight();
            double fq[3];
            if (P.bg && !P.bg->legacy()) {  // T(B_r + B_bg) - T(B_bg), as the smooth layer off the default path
              double br[3] = {Bq(0), Bq(1), Bq(2)};
              bq0 = 0.0;
              add_bg(*T, bq0);
              for (int c = 0; c < 3; ++c) Bq(c) += bq0(c);
              double bvg = 0, brg = 0, rb = 0;
              for (int c = 0; c < 3; ++c) {
                bvg += Bq(c) * gg[c];
                brg += br[c] * gg[c];
                rb += br[c] * (Bq(c) + bq0(c));
              }
              for (int c = 0; c < 3; ++c) fq[c] = -(br[c] * bvg + bq0(c) * brg - 0.5 * rb * gg[c]) / mu0 * wq;
            } else {
              add_bg(*T, Bq);
              const double b2 = Bq * Bq, bg = Bq(0) * gg[0] + Bq(1) * gg[1] + Bq(2) * gg[2];
              for (int c = 0; c < 3; ++c) fq[c] = -(Bq(c) * bg - 0.5 * b2 * gg[c]) / mu0 * wq;
            }
            for (int c = 0; c < 3; ++c) acc[c] += fq[c];
            acc[3] += xq(1) * fq[2] - xq(2) * fq[1];
            acc[4] += xq(2) * fq[0] - xq(0) * fq[2];
            acc[5] += xq(0) * fq[1] - xq(1) * fq[0];
          }
        }
      }
      for (size_t mi = 0; mi < mregs.size(); ++mi) {
        const std::string& name = mregs[mi];
        const auto& a0 = FTm.at(name);
        const bool contact = contacts.count(name) > 0, clustered = cluster_of[nsb + mi] >= 0;
        const bool egg = !clustered && !egg_bad.count(name) && FTegg.count(name);
        LayerForce lf;
        if (!egg) {
          const std::string reg = name;
          lf = layer_force([&](int e) { return magnetic(e) && ser_region[e] == reg; },
                           [&](int e) {
                             return e >= 0 && !(magnetic(e) && ser_region[e] == reg) && (source[e] || vbs[e] >= 0);
                           },
                           false);
        }
        const bool vol = egg || (!clustered && lf.delta > 0);
        const auto& a = egg ? FTegg.at(name) : vol ? lf.F : a0;
        const double F[3] = {a[0], a[1], a[2]}, Tq[3] = {a[3], a[4], a[5]}, Fs[3] = {a0[0], a0[1], a0[2]};
        for (int k = 0; k < 3; ++k) Fsum[k] += F[k];
        json& jm = fm[name];
        jm = {{"F_N", vec3(F)}, {"torque_Nm", vec3(Tq)},
              {"method", vol       ? "volume (eggshell) Maxwell stress"
                         : contact ? "surface Maxwell stress with the virtual gap at contacts"
                                   : "surface Maxwell stress"},
              {"F_surface_N", vec3(Fs)}};
        if (vol && !egg) {
          jm["layer_thickness_m"] = lf.delta;
          jm["layer_min_elements"] = lf.min_elements;
          layer_squeezed("magnetic body '" + name + "'", lf);
        }
        if (egg) jm["layer_min_elements"] = 1.0;
        std::set<std::string> touched = lf.touched;
        if (contact) {
          json cj = json::object();
          for (auto& [nb, c] : contacts.at(name)) {
            const double Fc[3] = {c.F[0], c.F[1], c.F[2]};
            cj[nb] = {{"F_N", vec3(Fc)}, {"F_Ht_body_N", vec3(c.Fb)}, {"F_Ht_neighbour_N", vec3(c.Fo)},
                      {"area_m2", c.area}, {"Ht_jump_relative", c.hg2 > 0 ? std::sqrt(c.jump2 / c.hg2) : 0.0}};
            touched.erase("region '" + nb + "'");
          }
          jm["contact"] = cj;
        }
        if (!vol && !touched.empty()) {
          std::string t;
          for (auto& w : touched) t += (t.empty() ? "" : ", ") + w;
          jm["touches"] = t;
          warnings.push_back("magnetic body '" + name + "' touches " + t +
                             ": no vacuum layer separates them, so its force is the surface integral of the Maxwell "
                             "stress, which samples the field at the body's surface and its edges and converges more "
                             "slowly than the volume form (docs/physics/forces.md)" +
                             (clustered ? std::string("; the total of the touching bodies is in forces.clusters") : "") +
                             (bgsrc::touches_dipole(t) ? std::string(".") + bgsrc::kDipoleLayerRemedy : std::string()));
        }
      }
      // each cluster: its total by the volume form around it, the sum of its bodies' forces (surface forms with the
      // contact tractions, opposite on the two sides of each contact), and the residual, the error of that split
      for (const std::vector<int>& ks : cl) {
        std::vector<std::string> names, regions;
        std::vector<char> in(nk, 0);
        for (int k : ks) {
          in[k] = 1;
          names.push_back(key_name(k));
          if (k < nsb)
            for (auto& r : bodies[k].names) regions.push_back(r);
          else
            regions.push_back(mregs[k - nsb]);
        }
        std::sort(names.begin(), names.end());
        std::sort(regions.begin(), regions.end());
        double sum[6] = {0, 0, 0, 0, 0, 0}, big = 0;
        for (int k : ks) {
          const json& jb = k < nsb ? fs[key_name(k)] : fm[key_name(k)];
          double fn = 0;
          for (int c = 0; c < 3; ++c) {
            sum[c] += jb["F_N"][c].get<double>();
            sum[3 + c] += jb["torque_Nm"][c].get<double>();
            fn += std::pow(jb["F_N"][c].get<double>(), 2);
          }
          big = std::max(big, std::sqrt(fn));
        }
        json jc = {{"bodies", names}, {"regions", regions}, {"bodies_F_sum_N", vec3(sum)},
                   {"bodies_torque_sum_Nm", vec3(sum + 3)}};
        const LayerForce l = layer_force([&](int e) { return ek[e] >= 0 && in[ek[e]]; },
                                         [&](int e) {
                                           return e >= 0 && !(ek[e] >= 0 && in[ek[e]]) && (source[e] || vbs[e] >= 0);
                                         },
                                         std::any_of(ks.begin(), ks.end(), [&](int k) { return k < nsb; }));
        if (l.delta > 0) {
          const double F[3] = {l.F[0], l.F[1], l.F[2]}, Tq[3] = {l.F[3], l.F[4], l.F[5]};
          const double r[3] = {sum[0] - F[0], sum[1] - F[1], sum[2] - F[2]};
          const double res = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
          big = std::max(big, std::sqrt(F[0] * F[0] + F[1] * F[1] + F[2] * F[2]));
          jc.update({{"F_N", vec3(F)}, {"torque_Nm", vec3(Tq)}, {"method", "volume (eggshell) Maxwell stress"},
                     {"layer_thickness_m", l.delta}, {"layer_min_elements", l.min_elements},
                     {"residual_F_N", vec3(r)}, {"residual_relative", big > 0 ? res / big : 0.0}});
          std::string who;
          for (auto& nm : names) who += (who.empty() ? "'" : ", '") + nm + "'";
          layer_squeezed("the cluster " + who, l);
          // a superconductor touching magnetic material: the split is not the closing-gap force whatever the residual
          const bool with_sc = std::any_of(ks.begin(), ks.end(), [&](int k) { return k < nsb; });
          if (res > 1e-2 * big || with_sc)
            coded_warning3({spec::EmFinding::Kind::warning,
                            Error(strcat("the touching bodies ", who, " feel together (", F[0], ", ", F[1], ", ", F[2],
                                         ") N (the volume form around them), where ",
                                         std::isfinite(res)
                                             ? strcat("their forces add up to (", sum[0], ", ", sum[1], ", ", sum[2],
                                                      ") N: the split among them, by surface tractions with the "
                                                      "virtual gap at the contacts, is off by at least ", res, " N (",
                                                      100.0 * res / big, " % of the largest force)")
                                             : std::string("their forces are not finite (their surface tractions take "
                                                           "a law that is not finite at the static field)"),
                                         with_sc ? std::string("; the split between a superconductor and the magnetic "
                                                               "material it touches is not the force through a "
                                                               "closing gap, by more than the residual shows")
                                                 : std::string(""),
                                         "; a force concentrated at the contact's edges, which no face traction "
                                         "carries, is the usual cause"),
                                  "/regions", "Use the cluster's total (forces.clusters); for the forces between the "
                                              "bodies resolve a small vacuum gap between them (docs/physics/forces.md).",
                                  model::codes::forces_contact_split,
                                  json{{"bodies", names}, {"F_N", vec3(F)}, {"bodies_F_sum_N", vec3(sum)}}.dump())});
        } else {
          jc["touches"] = l.touches;
        }
        jclusters.push_back(jc);
      }
    }
    double Fscale = 0;
    for (auto* grp : {&fw, &fs, &fm})
      for (auto& [k, v] : grp->items()) for (int i = 0; i < 3; ++i) Fscale = std::max(Fscale, std::fabs(v["F_N"][i].get<double>()));
    static_json["forces"] = {{"windings", fw}, {"superconductors", fs}, {"magnetic_materials", fm},
                             {"sum_F_N", vec3(Fsum)},
                             {"note", "forces on windings (J x B), superconductors and magnetic materials (Maxwell "
                                      "stress); for an isolated system the sum vanishes up to discretization "
                                      "(closure check)"},
                             {"largest_component_N", Fscale}};
    if (!jclusters.empty()) static_json["forces"]["clusters"] = jclusters;
    // ---- the inductances of a design with an object-form law (static.inductance, as in the axisymmetric engine): per
    // turn squared, for the current-driven windings in design order. incremental[i][j] = b_i . du_j, where
    // (K_T + M_eps) du_j = b_j with K_T the static Newton tangent at the final state, the static body constraints held
    // (fixed fluxoids and prescribed net currents keep their values; the background is fixed) and b_j the load of
    // winding j per ampere-turn: d(flux per turn of i) / d(ampere-turns of j). apparent[i] = b_i . A / (ampere-turns of
    // i): the flux per turn over the ampere-turns (null with a background, or for a winding without current).
    if (object_laws && !unit_windings.empty() && P.have_lab) {
      const int nw = static_cast<int>(unit_windings.size());
      log(1, strcat("inductances of the windings (", nw, " incremental solves)"));
      // the loads, cleaned as every solve cleans its right-hand side (no component along the discrete gradients that
      // vanish on the essential set): as functionals they then do not see the gradient part of a solution, which only
      // the gauge mass fixes, so the matrix is symmetric to the solver's accuracy and the fluxes are gauge-free
      mfem::Array<int> ess_s;
      essential(P.body_static, ess_s);
      std::vector<mfem::Vector> bw(nw);
      for (int k = 0; k < nw; ++k) {
        SourceJ Jk;
        Jk.by_attr[unit_windings[k].attr] = unit_windings[k].J;
        mfem::ParLinearForm lf(&fes);
        lf.AddDomainIntegrator(new mfem::VectorFEDomainLFIntegrator(Jk));
        lf.Assemble();
        bw[k].SetSize(fes.GetTrueVSize());
        lf.ParallelAssemble(bw[k]);
        for (int i : ess_s) bw[k](i) = 0.0;
        clean(P.body_static, ess_s, bw[k]);
      }
      // the tangent at the static state; at a state where the law is not finite (law_not_finite at the drive's first
      // iterate), the linear values: the iron's initial permeability, as the pickup
      NuTensorCoefficient tangent(P.static_law_finite ? P.A_lab.get() : nullptr, P.elem_bh, nu_attr, false, shell, bgp);
      mfem::ParBilinearForm aT(&fes);
      auto* cc = new mfem::CurlCurlIntegrator(tangent);
      cc->SetIntRule(&irq);
      aT.AddDomainIntegrator(cc);
      aT.AddDomainIntegrator(new mfem::VectorFEMassIntegrator(eps));
      aT.Assemble();
      if (!P.operator_terms.empty())
        for (auto& t : P.operator_terms)
          if (t.add_operator) t.add_operator(aT.SpMat(), OperatorTerms::tangent);
      aT.Finalize();
      std::unique_ptr<mfem::HypreParMatrix> KT(aT.ParallelAssemble());
      set_nu_mat(&tangent, OperatorTerms::tangent);
      Kcur = KT.get();  // the body reactions of the incremental problem
      auto held = ms;
      for (auto& v : held)
        for (auto& x : v) x.value = 0.0;
      std::vector<std::vector<double>> Linc(nw, std::vector<double>(nw, 0.0));
      mfem::Vector DU(fes.GetTrueVSize());
      const size_t first_record = body_constraint_solves.size();
      for (int j = 0; j < nw; ++j) {
        mfem::ParGridFunction du(&fes);
        json jtmp;
        solve_with_bodies(bodies, P.body_static, held, bw[j], du, jtmp, false);
        du.GetTrueDofs(DU);
        for (int i = 0; i < nw; ++i) Linc[i][j] = gdot(bw[i], DU);
        for (size_t r = first_record; r < body_constraint_solves.size(); ++r)  // these solves' records, labelled
          if (!body_constraint_solves[r].contains("problem"))
            body_constraint_solves[r]["problem"] = "inductance:" + unit_windings[j].name;
      }
      set_nu_mat(nullptr);
      Kcur = Kfull.get();
      // the apparent inductance: flux per turn over ampere-turns where the winding is the only source of its linkage
      std::string none_reason;  // a reason that nulls every entry
      if (P.bg) none_reason = "a background field: the linkage is not zero at zero winding current";
      for (const spec::Superconductor& sc : d.superconductors)
        if (none_reason.empty() && (sc.azimuthal.value != 0.0 || sc.poloidal.value != 0.0))
          none_reason = "the superconductor '" + sc.body + "' has trapped flux or a net current: the linkage is not zero "
                        "at zero winding current";
      if (none_reason.empty() && !P.newton_reason.empty() && P.newton_reason != "law_out_of_range")
        none_reason = "the static solve did not converge (" + P.newton_reason + "): its state is not the design's";
      json apparent = nullptr, reasons = json::array();
      bool any_null = false;
      if (none_reason.empty()) {
        mfem::Vector U(fes.GetTrueVSize());
        P.A_lab->GetTrueDofs(U);
        apparent = json::array();
        for (int k = 0; k < nw; ++k) {
          const double flux = gdot(bw[k], U), NIk = unit_windings[k].ampere_turns;
          std::string why;
          if (NIk == 0.0) why = "the winding carries no current";
          for (int j = 0; j < nw && why.empty(); ++j)
            if (j != k && unit_windings[j].ampere_turns != 0.0)
              why = "the winding '" + unit_windings[j].name + "' carries current too: the flux per turn holds the mutual "
                    "terms";
          apparent.push_back(why.empty() ? json(flux / NIk) : json(nullptr));
          reasons.push_back(why.empty() ? json(nullptr) : json(why));
          any_null = any_null || !why.empty();
        }
      }
      std::vector<std::string> names;
      for (const UnitWinding& u : unit_windings) names.push_back(u.name);
      json ind = {
          {"windings", names},
          {"incremental_H_per_turn2", Linc},
          {"apparent_H_per_turn2", apparent},
          {"note", "per turn squared, L_ij / (N_i N_j): incremental = d(flux per turn of i) / d(ampere-turns of j) about "
                   "the static state, from the tangent of the static model; apparent = flux per turn over ampere-turns, "
                   "where the winding is the only source of its linkage"}};
      if (!none_reason.empty()) ind["apparent_null_reason"] = none_reason;
      if (any_null) ind["apparent_null_reasons"] = reasons;
      static_json["inductance"] = ind;
    }
    if (d.mechanics.enabled) {  // 3D mechanics (model3d_mech.cpp) reads J after this block
      P.J_static = std::make_unique<SourceJ>(J);
      P.J_keep = std::move(keep_alive), P.J_keep_fes = std::move(keep_fes), P.J_keep_fec = std::move(keep_fec);
    }
  }

  lap("static_s");
  // ------------------------------------------------------------ pickup mode
  // azimuthal: a closed conductor carries the readout current around the z axis (prescribed net current on
  //            its loop about the axis; the 3D form of the axisymmetric ideal slit);
  // port:      the readout current crosses a gap region between two faces of one conductor.
  json pick_json;
  if (d.pickup) {
    const bool az_pick = d.pickup->kind == spec::Pickup::Kind::Azimuthal;
    AXMP_REQUIRE(az_pick || d.pickup->kind == spec::Pickup::Kind::Port,
                "3D designs use pickup type 'azimuthal' or 'port'", "/pickup/type",
                "'azimuthal': {\"type\": \"azimuthal\", \"conductor\": NAME} for a closed ring carrying the readout "
                "current around the z axis; 'port': a gap region bridging two faces of one conductor.");
    std::vector<int> body_rf_ser;
    std::vector<Body> bodies = build_bodies(true, P.body_rf, &body_rf_ser);
    P.I_pick = o.pickup_current;
    mfem::Vector b(fes.GetTrueVSize());  // assembled readout source (true dofs)
    b = 0.0;
    int pick_body = -1;
    if (az_pick) {
      for (size_t bi = 0; bi < bodies.size(); ++bi)
        if (std::find(bodies[bi].names.begin(), bodies[bi].names.end(), d.pickup->conductor) != bodies[bi].names.end())
          pick_body = static_cast<int>(bi);
      AXMP_REQUIRE(pick_body >= 0, "pickup conductor '" + d.pickup->conductor + "' is not a conductor body", "/pickup/conductor");
    } else {
    auto prepare_port = [&](const std::string& region, const spec::Vec3& toward,
                            Model3D::Impl::ExtraPort* extra, mfem::Vector& source) {
    const bool primary = extra == nullptr;
    const std::string path = primary ? "/pickup/port" : "/fullwave/ports/" + extra->name;
    const int pattr = P.attr_of_region.at(region);
    auto& h1c_store = primary ? P.port_h1c : extra->h1c;
    auto& h1_store = primary ? P.port_h1 : extra->h1;
    auto& V_store = primary ? P.port_V : extra->V;
    auto& diagnostics = primary ? P.port_diagnostics : extra->diagnostics;
    // terminal patches (serial mesh faces): port-element faces shared with RF-conductor elements, grouped by
    // edge adjacency
    mfem::Mesh& sm = *P.serial;
    std::vector<int> tfaces;
    mfem::Array<int> fcs, ori;
    for (int e = 0; e < nser; ++e) {
      if (P.ser_attr[e] != pattr) continue;
      sm.GetElementFaces(e, fcs, ori);
      for (int f : fcs) {
        int e1, e2;
        sm.GetFaceElements(f, &e1, &e2);
        int other = e1 == e ? e2 : e1;
        if (other >= 0 && body_rf_ser[other] >= 0) tfaces.push_back(f);
      }
    }
    // one or more gap pieces, each with two terminal patches oriented by `toward` (port_terminals)
    const PortTerminals pt = port_terminals(sm, P.ser_attr, pattr, tfaces, toward, path, !primary);
    const int npatch = pt.patches;
    {
      std::map<int, std::set<int>> patch_bodies;  // every terminal patch must touch exactly one conductor body
      std::set<int> all_bodies;
      std::map<int, int> face_body;
      for (const auto& [f, p] : pt.patch) {
        int e1, e2;
        sm.GetFaceElements(f, &e1, &e2);
        const int other = P.ser_attr[e1] == pattr ? e2 : e1;
        patch_bodies[p].insert(body_rf_ser[other]);
        all_bodies.insert(body_rf_ser[other]);
        face_body[f] = body_rf_ser[other];
      }
      for (const auto& [p, bodies_p] : patch_bodies)
        AXMP_REQUIRE(bodies_p.size() == 1, "each current-port terminal must touch exactly one connected conductor body",
                    path);
      AXMP_REQUIRE(!primary || all_bodies.size() == 1,
                  "the readout port connects two different conductors: the readout current has no closed path",
                  path, "Join the conductors on the two sides of the port (e.g. with a short).");
      check_piece_pairing(pt, face_body, sm, P.ser_attr, pattr, path);
      for (const auto& w : pt.warnings) warnings.push_back(w);
    }
    // conduction solve in the port: V = 1 on terminal 0, 0 on terminal 1 (kept for the full-wave analysis)
    h1c_store = std::make_unique<mfem::H1_FECollection>(P.order, 3);
    h1_store = std::make_unique<mfem::ParFiniteElementSpace>(&pm, h1c_store.get());
    mfem::ParFiniteElementSpace& h1 = *h1_store;
    mfem::Vector sig(max_attr);
    sig = 0.0;
    sig(pattr - 1) = 1.0;
    mfem::PWConstCoefficient sigma(sig);
    mfem::ParBilinearForm k(&h1);
    k.AddDomainIntegrator(new mfem::DiffusionIntegrator(sigma, &port_feed_rule(P.order)));
    k.Assemble();
    V_store = std::make_unique<mfem::ParGridFunction>(&h1);
    mfem::ParGridFunction& V = *V_store;
    V = 0.0;
    // port and terminal DOFs: local element faces correspond to the serial ones in element-face order
    // (the partitioned elements keep the serial vertex order); markers are OR-synchronized across ranks
    mfem::Array<int> in_port(h1.GetVSize()), term0(h1.GetVSize()), term1(h1.GetVSize());
    in_port = 0;
    term0 = 0;
    term1 = 0;
    mfem::Array<int> dofs, lf, lo;
    for (int e = 0; e < ne; ++e) {
      if (pm.GetAttribute(e) != pattr) continue;
      h1.GetElementDofs(e, dofs);
      for (int dd : dofs) in_port[dd] = 1;
      pm.GetElementFaces(e, lf, lo);
      sm.GetElementFaces(P.loc2ser[e], fcs, ori);
      for (int k = 0; k < fcs.Size(); ++k) {
        auto it = pt.terminal.find(fcs[k]);
        if (it == pt.terminal.end()) continue;
        h1.GetFaceDofs(lf[k], dofs);
        for (int dd : dofs) (it->second == 0 ? term0 : term1)[dd] = 1;
      }
    }
    h1.Synchronize(in_port);
    h1.Synchronize(term0);
    h1.Synchronize(term1);
    // terminal values: port_terminals made terminal 1 the side further along `toward` in every piece, so the
    // current J = -sigma grad V (normalized below to a positive I_pick) flows along `toward`
    const double v0 = 1.0, v1 = 0.0;
    std::vector<char> essv(h1.GetVSize(), 0);
    for (int i = 0; i < h1.GetVSize(); ++i) {
      if (term0[i]) { essv[i] = 1; V(i) = v0; }
      if (term1[i]) { essv[i] = 1; V(i) = v1; }
    }
    mfem::Array<int> ess_h1;
    for (int i = 0; i < h1.GetVSize(); ++i) {
      if (!in_port[i] || essv[i]) {
        int t = h1.GetLocalTDofNumber(i);
        if (t >= 0) ess_h1.Append(t);
      }
    }
    mfem::ParLinearForm zb(&h1);
    zb.Assemble();
    zb = 0.0;
    mfem::OperatorPtr Kop;
    mfem::Vector X, B;
    keep_eliminated_rows(k, ess_h1);  // the DOFs outside the port: zero rows (hypre on a GPU would drop them)
    k.FormLinearSystem(ess_h1, V, zb, Kop, X, B);
    mfem::HypreBoomerAMG amg(*Kop.As<mfem::HypreParMatrix>());
    amg.SetPrintLevel(0);
    mfem::HyprePCG pcg(*Kop.As<mfem::HypreParMatrix>());
    pcg.SetTol(1e-12);
    pcg.SetMaxIter(500);
    pcg.SetPrintLevel(0);
    pcg.SetPreconditioner(amg);
    pcg.Mult(B, X);
    int port_its = 0;
    pcg.GetNumIterations(port_its);
    if (port_its >= 500)
      warnings.push_back("readout port: the conduction solve reached its iteration cap." + worst_elements_note(P));
    // Refine to the rounding floor. J = -grad V enters the full-wave right-hand side, and its discrete divergence
    // at the free port nodes is this solve's residual; at low frequency the field amplifies that charge by about
    // (k h)^-2 (a 1.2e-14 relative residual gave a 12 % error in a port's electric energy at 100 Hz).
    int refine_steps = 0;
    {
      mfem::Vector r(B.Size()), dx(B.Size());
      const double nb = std::sqrt(std::max(allsum(B * B), 1e-300));
      double prev = 1e300;
      for (int step = 0; step < 4; ++step) {
        Kop->Mult(X, r);
        r -= B;
        r *= -1.0;  // r = B - K X
        const double rel = std::sqrt(allsum(r * r)) / nb;
        if (rel < 1e-17 || rel > 0.5 * prev) break;  // at the floor, or no longer improving
        prev = rel;
        dx = 0.0;
        pcg.Mult(r, dx);
        X += dx;
        ++refine_steps;
      }
    }
    mfem::Vector port_residual(B.Size());
    Kop->Mult(X, port_residual);
    port_residual -= B;
    const double port_rel = std::sqrt(allsum(port_residual * port_residual) /
                                      std::max(allsum(B * B), 1e-300));
    log(2, strcat("  port conduction solve: ", port_its, " PCG iterations, ", refine_steps,
                  " refinement steps, relative residual ", port_rel));
    if (!(std::isfinite(port_rel) && port_rel < 1e-8)) {  // port_rel is global: every rank takes this branch
      throw Error(strcat("port conduction solve failed its true-residual check (relative residual ", port_rel,
                         " after ", port_its, " PCG iterations and ", refine_steps,
                         " refinement steps; the gate is 1e-8)"),
                  path, worst_elements_note(P, "").substr(1));
    }
    k.RecoverFEMSolution(X, zb, V);
    // raw current with sigma = 1: I = int |grad V|^2 dV (unit voltage), and per piece
    double Iraw = 0;
    std::vector<double> Ik(pt.pieces, 0.0);
    mfem::Vector gV(3);
    for (int e = 0; e < ne; ++e) {
      if (pm.GetAttribute(e) != pattr) continue;
      AXMP_REQUIRE(pm.GetElementBaseGeometry(e) == mfem::Geometry::TETRAHEDRON,
                  "a port region must be meshed with tetrahedra (its feed integrals share one tetrahedron rule)", "/pickup");
      mfem::ElementTransformation* T = pm.GetElementTransformation(e);
      const auto& ir = port_feed_rule(P.order);
      double Ie = 0;
      for (int q = 0; q < ir.GetNPoints(); ++q) {
        T->SetIntPoint(&ir.IntPoint(q));
        V.GetGradient(*T, gV);
        Ie += (gV * gV) * ir.IntPoint(q).weight * T->Weight();
      }
      Iraw += Ie;
      Ik[pt.piece_of.at(P.loc2ser[e])] += Ie;
    }
    Iraw = allsum(Iraw);
    AXMP_REQUIRE(Iraw > 0, "the port conduction problem carries no current", path);
    std::vector<std::string> piece_warn;
    const json pieces_json = port_pieces_json(pt, Ik, Iraw, region, piece_warn);
    for (const auto& w : piece_warn) warnings.push_back(w);
    if (pt.pieces > 1)
      log(1, strcat("distributed port '", region, "': ", pt.pieces, " pieces fed in parallel"));
    const double scale = -P.I_pick / Iraw;  // J = -sigma grad V, normalized to I_pick
    if (primary) { P.port_scale = scale; P.port_attr = pattr; }
    else { extra->scale = scale; extra->attr = pattr; }
    diagnostics = {{"region", region}, {"terminal_patches", npatch}, {"port_pieces", pt.pieces},
                   {"conduction_relative_residual", port_rel}, {"conduction_refinement_steps", refine_steps},
                   {"raw_conductance_m", Iraw},
                   {"normalization_current_A", P.I_pick}, {"toward", {toward.x,toward.y,toward.z}}};
    if (pt.pieces > 1) diagnostics["pieces"] = pieces_json;
    SourceJ Jp;
    mfem::ParGridFunction* Vp = &V;
    Jp.by_attr[pattr] = [Vp, scale](const mfem::Vector&, mfem::ElementTransformation& T, mfem::Vector& out) {
      mfem::Vector g(3);
      Vp->GetGradient(T, g);
      out(0) = scale * g(0);
      out(1) = scale * g(1);
      out(2) = scale * g(2);
    };
    mfem::ParLinearForm bl(&fes);
    bl.AddDomainIntegrator(new mfem::VectorFEDomainLFIntegrator(Jp, &port_feed_rule(P.order)));
    bl.Assemble();
    bl.ParallelAssemble(source);
    };
    prepare_port(d.pickup->port, d.pickup->toward, nullptr, b);
    P.extra_ports.clear();
    P.extra_ports.reserve(d.fullwave.ports.size());
    for (const auto& port : d.fullwave.ports) {
      P.extra_ports.emplace_back();
      auto& extra = P.extra_ports.back();
      extra.name = port.name;
      extra.region = port.region;
      mfem::Vector unused_source(fes.GetTrueVSize());
      spec::Vec3 direction = port.toward;
      prepare_port(port.region, direction, &extra, unused_source);
    }
    }
    // RF states: fluxoid conserved, except the azimuthal pickup loop (net current I) and the loops about the
    // axis of slit bodies (no net current), as in the axisymmetric engine
    std::vector<std::vector<MasterSpec>> ms(bodies.size());
    for (size_t bi = 0; bi < bodies.size(); ++bi) {
      const spec::Superconductor* st = state_of(bodies[bi].names);
      const bool slit = st && st->azimuthal_slit;
      const bool is_pick = az_pick && static_cast<int>(bi) == pick_body;
      int naz = 0;
      for (size_t j = 0; j < bodies[bi].lifts.size(); ++j) {
        const int gt = bodies[bi].geo_type[j];
        if ((is_pick || slit) && gt < 0)
          throw Error("conductor '" + bodies[bi].names.front() + "': its loops are not loops about the z axis (no exact "
                      "geometric cut), so the readout or slit condition cannot be assigned", "/pickup/conductor");
        if (gt == 0 && (is_pick || slit)) {
          ms[bi].push_back({false, is_pick ? P.I_pick : 0.0});  // prescribed net current (period exactly 1)
          ++naz;
        } else {
          ms[bi].push_back({true, 0.0});
        }
      }
      AXMP_REQUIRE(!is_pick || naz == 1,
                  strcat("the azimuthal pickup conductor must be a closed ring about the z axis (loops around the axis: ",
                         naz, ")"), "/pickup/conductor", "For a real slit with a readout gap use a 'port' pickup.");
    }
    auto ms0 = ms;  // homogeneous states (circuit responses)
    for (auto& v : ms0)
      for (auto& x : v) x.value = 0.0;
    P.A_pick = std::make_unique<mfem::ParGridFunction>(&fes);
    json jb;
    log(1, "solving pickup mode (3D)");
    // iron: secant permeability at the static field (same convention as the axisymmetric engine); an object-form law:
    // its small-signal model (SmallSignalCoefficient)
    std::unique_ptr<NuTensorCoefficient> secant;
    std::unique_ptr<SmallSignalCoefficient> small;
    mfem::MatrixCoefficient* pick_nu = nullptr;
    std::unique_ptr<mfem::HypreParMatrix> Ksec;
    if (nonlinear && (P.have_lab || object_laws)) {
      // at a static state where the law is not finite (law_not_finite at the drive's first iterate): the linear values
      const mfem::ParGridFunction* bias = P.have_lab && P.static_law_finite ? P.A_lab.get() : nullptr;
      if (object_laws) {
        small = std::make_unique<SmallSignalCoefficient>(bias, P.elem_bh, P.elem_mat, nu_attr, shell, bgp);
        pick_nu = small.get();
      } else {
        secant = std::make_unique<NuTensorCoefficient>(bias, P.elem_bh, nu_attr, true, shell, bgp);
        pick_nu = secant.get();
      }
      mfem::ParBilinearForm as(&fes);
      auto* cc = new mfem::CurlCurlIntegrator(*pick_nu);
      cc->SetIntRule(&irq);
      as.AddDomainIntegrator(cc);
      as.AddDomainIntegrator(new mfem::VectorFEMassIntegrator(eps));
      as.Assemble();
      const int pick_kind = small ? OperatorTerms::small_signal : OperatorTerms::secant;
      if (!P.operator_terms.empty())
        for (auto& t : P.operator_terms)
          if (t.add_operator) t.add_operator(as.SpMat(), pick_kind);
      as.Finalize();
      Ksec.reset(as.ParallelAssemble());
      set_nu_mat(pick_nu, pick_kind);
      Kcur = Ksec.get();
    }
    solve_with_bodies(bodies, P.body_rf, ms, b, *P.A_pick, jb, false);
    if (!circs.empty()) {
      // persistent circuits respond to the readout current with linkage change zero
      const int nc = static_cast<int>(circs.size());
      std::vector<std::unique_ptr<mfem::ParGridFunction>> uc(nc);
      for (int c = 0; c < nc; ++c) {
        uc[c] = std::make_unique<mfem::ParGridFunction>(&fes);
        json jtmp;
        solve_with_bodies(bodies, P.body_rf, ms0, circs[c].b, *uc[c], jtmp, false);
      }
      Eigen::MatrixXd M(nc, nc);
      Eigen::VectorXd r(nc);
      mfem::Vector U(fes.GetTrueVSize()), Uk(fes.GetTrueVSize());
      P.A_pick->GetTrueDofs(U);
      for (int c = 0; c < nc; ++c) {
        r(c) = -gdot(circs[c].b, U);
        for (int k = 0; k < nc; ++k) {
          uc[k]->GetTrueDofs(Uk);
          M(c, k) = gdot(circs[c].b, Uk);
        }
      }
      Eigen::VectorXd dI = M.fullPivLu().solve(r);
      for (int c = 0; c < nc; ++c) P.A_pick->Add(dI(c), *uc[c]);
      json pc = json::array();
      for (int c = 0; c < nc; ++c) pc.push_back({{"name", circs[c].name}, {"current_per_readout_ampere", dI(c)}});
      jb = json{{"bodies", jb}, {"circuits", pc}};
    }
    set_nu_mat(nullptr);
    Kcur = Kfull.get();
    P.have_pick = true;
    double Wp = energy(*P.A_pick, pick_nu ? 2 : 0);
    pick_json = {{"current_A", P.I_pick}, {"L_p_H", 2 * Wp / (P.I_pick * P.I_pick)}, {"energy_J", Wp}, {"bodies", jb}};
    if (az_pick) {
      // second estimate: fluxoid of the pickup loop per ampere (its generator has period exactly 1)
      const json& jbs = jb.is_object() && jb.contains("bodies") ? jb["bodies"] : jb;
      double flux = 0;
      for (size_t j = 0; j < bodies[pick_body].lifts.size(); ++j)
        if (bodies[pick_body].geo_type[j] == 0) flux = jbs[pick_body]["generators"][j]["fluxoid_coefficient"].get<double>();
      pick_json["kind"] = "azimuthal";
      pick_json["conductor"] = d.pickup->conductor;
      pick_json["L_p_from_flux_H"] = flux / P.I_pick;
    } else {
      pick_json["kind"] = "port";
      pick_json["port"] = d.pickup->port;
      pick_json["note"] = "net_current_A of the conductor touched by the port includes the port source (not a physical current)";
      pick_json["port_feed"] = P.port_diagnostics;  // terminal patches, pieces and their current fractions, conduction
                                                    // residual (also in full-wave `ports`)
    }
    if (object_laws) {
      // the first-order data uncertainty of L_p (as the 2D engine): (1/I^2) int (e . B_pick)^2 s nu_d dV over the
      // elements whose model is "differential", s the law report's spread of the differential permeability
      double u = 0.0;
      mfem::Vector Bp3(3), Bs3(3);
      for (int e = 0; e < ne; ++e) {
        const BHLaw* law = P.elem_bh[e];
        const spec::Material* mt = P.elem_mat[e];
        // (none at a static state where the law is not finite: the pickup took the iron's initial permeability)
        if (!law || in_shell(e) || !P.static_law_finite || !small_signal::object_law(*mt) ||
            small_signal::model_of(*mt) != small_signal::Model::differential)
          continue;
        const double spread = small_signal::differential_spread(*mt);
        mfem::ElementTransformation* T = pm.GetElementTransformation(e);
        for (int q = 0; q < irq.GetNPoints(); ++q) {
          const mfem::IntegrationPoint& ip = irq.IntPoint(q);
          T->SetIntPoint(&ip);
          P.A_pick->GetCurl(*T, Bp3);
          P.A_lab->GetCurl(*T, Bs3);
          if (bgp) {
            double bb[3];
            background_at(P, *T, ip, bb);
            for (int i = 0; i < 3; ++i) Bs3(i) += bb[i];
          }
          const double b = Bs3.Norml2();
          if (!(b > 0.0)) continue;
          const double eB = (Bs3 * Bp3) / b;
          u += eB * eB * spread * law->dHdB(b) * ip.weight * T->Weight();
        }
      }
      pick_json["L_p_data_uncertainty_H"] = allsum(u) / (P.I_pick * P.I_pick);
    }
    if (object_laws) {  // the small-signal model of each object-form law and its findings (as the 2D engine)
      std::map<std::string, std::set<std::string>> regions_of;
      for (const spec::Region& g : d.regions)
        if (small_signal::object_law(d.materials.at(g.material))) regions_of[g.material].insert(g.name);
      // the largest static |B| of each material: the final pass of the static solve, reduced over the ranks
      const json no_regions = json::object();
      const json& rec = static_json.contains("nonlinear") && static_json["nonlinear"].contains("regions")
                            ? static_json["nonlinear"]["regions"] : no_regions;
      json ss = json::object();
      for (const auto& [name, regs] : regions_of) {
        const spec::Material& m = d.materials.at(name);
        double bias = 0.0;
        for (const std::string& r : regs)
          if (rec.contains(r)) bias = std::max(bias, rec[r].value("B_max_T", 0.0));
        ss[name] = {{"model", m.bh.small_signal_model}, {"source", m.bh.small_signal_given ? "given" : "default"},
                    {"max_bias_T", bias}};
        for (spec::EmFinding& f : small_signal::findings(m, name, std::vector<std::string>(regs.begin(), regs.end()),
                                                         bias, ss[name])) {
          warnings.push_back(f.error.code() + ": " + f.error.message());
          spec::append_finding(run_sink, std::move(f));
        }
      }
      pick_json["small_signal"] = ss;
    }
  }

  lap("pickup_s");
  // ------------------------------------------------------------ post
  json R;
  R["static"] = static_json;
  if (P.bg && !P.bg->legacy()) {  // the kinds, frames and memory of a background off the default path
    R["static"]["background"] = P.bg->describe();
    R["static"]["background"]["psi_established"] = static_cast<bool>(d.pickup);
    if (!bg_source_resolution.is_null()) R["static"]["background"]["source_resolution"] = bg_source_resolution;
  }
  R["pickup"] = pick_json;
  // W: the stored energy; with a background and nonlinear iron it is not defined (null), and so is everything read
  // from it below (W_mag_J, g_factor, the benchmarks' W_mag_at_req_J and cost)
  double Psi = 0, W = bgnl ? 0.0 : static_json["energy_J"].get<double>();
  if (P.have_pick) {
    mfem::Vector Av(3), Bv(3);
    for (int e = 0; e < ne; ++e) {
      mfem::ElementTransformation* T = pm.GetElementTransformation(e);
      const auto& ir = mfem::IntRules.Get(pm.GetElementBaseGeometry(e), 2 * P.order + 1);
      for (int q = 0; q < ir.GetNPoints(); ++q) {
        T->SetIntPoint(&ir.IntPoint(q));
        P.A_pick->GetVectorValue(*T, ir.IntPoint(q), Av);
        P.A_lab->GetCurl(*T, Bv);
        add_bg(*T, Bv);
        Psi += (Av * Bv) * ir.IntPoint(q).weight * T->Weight();
      }
    }
    Psi = allsum(Psi) / P.I_pick;
    double Psi2 = 0;
    {
      mfem::Vector Av(3), Bv(3);
      for (int e = 0; e < ne; ++e) {
        mfem::ElementTransformation* T = pm.GetElementTransformation(e);
        const auto& ir = mfem::IntRules.Get(pm.GetElementBaseGeometry(e), 2 * P.order + 1);
        for (int q = 0; q < ir.GetNPoints(); ++q) {
          T->SetIntPoint(&ir.IntPoint(q));
          P.A_lab->GetVectorValue(*T, ir.IntPoint(q), Av);
          if (P.bg && !in_shell(e)) {
            mfem::Vector x(3);
            T->Transform(ir.IntPoint(q), x);
            double bb[3], aa[3];
            if (P.bg->legacy()) {
              P.bg_at(x, bb, aa);
            } else {  // the terms that enter the pickup flux ("psi": false ones are left out)
              P.bg->eval_psi(x.GetData(), aa);
              for (int k = 0; k < 3; ++k) aa[k] *= P.bg_scale;
            }
            for (int k = 0; k < 3; ++k) Av(k) += aa[k];
          }
          P.A_pick->GetCurl(*T, Bv);
          Psi2 += (Av * Bv) * ir.IntPoint(q).weight * T->Weight();
        }
      }
      Psi2 = allsum(Psi2) / P.I_pick;
    }
    // The exterior term (A_bg . n does not vanish on the domain sphere: a background off the axis through the sphere's
    // centre, or a grid_A): E = oint_S psi_p (A_bg . n) dS, added before the orientation step below
    const auto& tw0 = d.pickup->toward;
    const bool automatic0 = tw0.x == 0 && tw0.y == 0 && tw0.z == 0;
    PsiExterior ext;
    // every 3D static mesh has the mapped shell (only rf_only meshes lack it, and they have no static solve)
    AXMP_REQUIRE(!(P.bg && !P.bg->legacy()) || shell.attr > 0,
                 "internal: a 3D static solve with a background off the default path and no mapped shell (the domain "
                 "sphere of the pickup flux's exterior term)",
                 "/mesh");
    const bool have_ext = P.bg && shell.attr > 0 && psi_exterior_needed(*P.bg, shell.c, shell.R1);
    if (have_ext) {
      ext = psi_exterior(pm, *P.A_pick, shell.attr, *P.bg, P.bg_scale, shell.c, shell.R1, P.I_pick, Psi2, automatic0);
      for (Error& w : ext.warnings) add_finding(warning_finding(std::move(w)));
      R["checks"]["Psi_exterior"] = ext.report;
    }
    R["checks"]["Psi_A_pick_dot_B_lab"] = Psi;
    R["checks"]["Psi_A_lab_dot_B_pick"] = Psi2;
    R["checks"]["Psi_reciprocity_rel_diff"] = Psi != 0 ? (Psi2 - Psi) / Psi : 0.0;
    // With a background the primary form int A_pick . B_lab is ill-defined: B_bg is cut at R1 (the shell is excluded),
    // which leaves a jump of its normal component there, so the form depends on the gauge of A_pick, i.e. on the
    // per-element gauge mass and so on the mesh (0.70-0.88 of the correct value for a uniform field over meshes and
    // radii; 2/3 in the Coulomb gauge). The reciprocal form int (A_lab + A_bg) . B_pick needs nothing outside R1 for a
    // readout inside it when A_bg is azimuthal about an axis through the sphere's centre (no readout current crosses a
    // spherical cap outside R1, so the azimuthal average of B_pick,phi that A_bg sees vanishes there), and it is the
    // form the axisymmetric engine reports; otherwise the exterior term E (above) adds what lies outside. With a
    // background the reciprocal form with E is the reported Psi; the primary form stays as a diagnostic.
    const double Psi_primary = Psi;
    if (P.bg) {
      Psi = Psi2 + ext.E;
      const double ratio = Psi != 0 ? Psi_primary / Psi : 0.0;  // relative to the reported Psi
      if (!(std::fabs(ratio - 1) <= 1e-3))
        warnings.push_back(strcat("Psi with the background is the reciprocal form int (A_lab + A_bg) . B_pick", 
                                  have_ext ? " with the exterior term" : "", "; the "
                                  "primary form int A_pick . B_lab, which cuts the background at the domain sphere "
                                  "and so depends on the gauge (the mesh), is ", ratio,
                                  " of it (checks.Psi_primary_form)"));
    }
    R["checks"]["Psi_reported_form"] = P.bg ? "reciprocal: int (A_lab + A_bg) . B_pick (background present)"
                                            : "primary: int A_pick . B_lab";
    if (have_ext)
      R["checks"]["Psi_reported_form"] =
          "reciprocal with the exterior term: int (A_lab + A_bg) . B_pick + oint_S psi_p A_bg . n";
    if (P.bg && !P.bg->legacy()) {
      std::string excluded;
      for (int k = 0; k < P.bg->n_terms(); ++k)
        if (!P.bg->psi_enabled(k)) excluded += (excluded.empty() ? "" : ", ") + P.bg->term_path(k);
      if (!excluded.empty())
        R["checks"]["Psi_reported_form"] =
            R["checks"]["Psi_reported_form"].get<std::string>() + "; background terms excluded from Psi: " + excluded;
    }
    // Orientation convention (matches the axisymmetric engine): without an explicit
    // `toward`, the readout current direction is chosen so that Psi >= 0.
    const auto& tw = d.pickup->toward;
    const bool automatic = tw.x == 0 && tw.y == 0 && tw.z == 0;
    double orientation = 1.0;
    if (automatic && Psi < 0) {
      Psi = -Psi;
      orientation = -1.0;
      *P.A_pick *= -1.0;
      P.port_scale = -P.port_scale;  // the readout current runs the other way
    }
    if (P.bg)
      R["checks"]["Psi_primary_form"] = {
          {"value_SI_H_T_m2", orientation * Psi_primary},
          {"over_reported", Psi2 + ext.E != 0 ? Psi_primary / (Psi2 + ext.E) : 0.0},
          {"scope", "int A_pick . B_lab with the background cut at the domain sphere: gauge- and mesh-dependent, a "
                    "diagnostic only; oriented as the reported Psi (Psi_A_pick_dot_B_lab is before the orientation)"}};
    R["pickup"]["orientation"] = automatic ? "automatic (current direction chosen so that Psi >= 0)"
                                           : "set by pickup.toward";
    if (P.nranks > 1) P.view_A_pick = gather(*P.A_pick);
  }
  const double Lp = P.have_pick ? pick_json["L_p_H"].get<double>() : 0.0;
  const double F = Lp > 0 ? std::pow(Psi, 4) / (Lp * Lp) : 0.0;
  // extents (all non-air elements) and cold envelope
  double rmax = 0, zmin = 1e300, zmax = -1e300, crmax = 0, czmin = 1e300, czmax = -1e300;
  double iron_kg = 0;
  {
    mfem::Array<int> vv;
    for (int e = 0; e < ne; ++e) {
      if (P.elem_region[e] == "air" || in_shell(e)) continue;
      const auto* m = P.elem_mat[e];
      bool wind = std::any_of(d.windings.begin(), d.windings.end(), [&](auto& w) { return w.region == P.elem_region[e]; });
      bool cold = !m->warm && (wind || m->kind != spec::MaterialKind::Vacuum);
      pm.GetElementVertices(e, vv);
      for (int v : vv) {
        const double* x = pm.GetVertex(v);
        double r = std::hypot(x[0], x[1]);
        rmax = std::max(rmax, r);
        zmin = std::min(zmin, x[2]);
        zmax = std::max(zmax, x[2]);
        if (cold) {
          crmax = std::max(crmax, r);
          czmin = std::min(czmin, x[2]);
          czmax = std::max(czmax, x[2]);
        }
      }
      if (m->kind == spec::MaterialKind::Iron) iron_kg += m->density * pm.GetElementVolume(e);
    }
    rmax = allmax(rmax);
    zmin = allmin(zmin);
    zmax = allmax(zmax);
    crmax = allmax(crmax);
    czmin = allmin(czmin);
    czmax = allmax(czmax);
    iron_kg = allsum(iron_kg);
  }
  const double A_cold = crmax > 0 ? 2 * pi * crmax * (crmax + (czmax - czmin)) : 0.0;
  // peak fields and superconductor surface fields
  double peak = 0;
  std::map<std::string, double> by_region, sc_peak, sc_peak_regular;
  json sharp_json = json::array();
  {
    mfem::Vector Bv(3);
    for (int e = 0; e < ne; ++e) {
      if (P.body_static[e] >= 0 || in_shell(e)) continue;  // shell fields are mapped, not physical
      mfem::ElementTransformation* T = pm.GetElementTransformation(e);
      const auto& ir = mfem::IntRules.Get(pm.GetElementBaseGeometry(e), 2 * P.order);
      for (int q = 0; q < ir.GetNPoints(); ++q) {
        T->SetIntPoint(&ir.IntPoint(q));
        P.A_lab->GetCurl(*T, Bv);
        add_bg(*T, Bv);
        double B = Bv.Norml2();
        peak = std::max(peak, B);
        by_region[P.elem_region[e]] = std::max(by_region[P.elem_region[e]], B);
      }
    }
    peak = allmax(peak);
    {  // every region present outside the bodies and the shell, in the same order on every rank
      std::set<std::string> names;
      for (int s2 = 0; s2 < nser; ++s2)
        if (body_static_ser[s2] < 0 && !(shell.attr > 0 && P.ser_attr[s2] == shell.attr)) names.insert(ser_region[s2]);
      std::map<std::string, double> all;
      for (const auto& nm : names) all[nm] = allmax(by_region.count(nm) ? by_region[nm] : 0.0);
      by_region = all;
    }
    // faces between static bodies and other elements (gathered serial view)
    mfem::ParMesh& vm = P.vmesh();
    const mfem::ParGridFunction& vA = *P.vA_lab();
    const std::vector<int>& vbs = P.vbody_static();
    const auto& ir2 = mfem::IntRules.Get(mfem::Geometry::TRIANGLE, 2 * P.order);
    // Sharp convex edges of the bodies (interior dihedral angle < 150 deg): the vacuum field is singular there
    // and its surface maximum grows under refinement. The "regular" peak excludes points within three face
    // sizes of such edges (as the 2D engine does near corners).
    struct SharpEdge {
      double a[3], b[3], delta, angle_deg;
      std::string body;
    };
    std::vector<SharpEdge> sharp;
    {
      struct FaceInfo {
        double n[3], c[3], size;
        int body_elem;
      };
      std::map<int, FaceInfo> bf;          // body boundary faces
      std::map<int, std::vector<int>> ef;  // edge -> body boundary faces
      mfem::Array<int> fv, fe, fo, ev;
      for (int f = 0; f < vm.GetNumFaces(); ++f) {
        int e1, e2;
        vm.GetFaceElements(f, &e1, &e2);
        if (e1 < 0 || e2 < 0) continue;
        const bool b1 = vbs[e1] >= 0, b2 = vbs[e2] >= 0;
        if (b1 == b2) continue;
        const int eb = b1 ? e1 : e2;
        vm.GetFaceVertices(f, fv);
        const double *p0 = vm.GetVertex(fv[0]), *p1 = vm.GetVertex(fv[1]), *p2 = vm.GetVertex(fv[2]);
        FaceInfo fi;
        const double u[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]}, w[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
        fi.n[0] = u[1] * w[2] - u[2] * w[1];
        fi.n[1] = u[2] * w[0] - u[0] * w[2];
        fi.n[2] = u[0] * w[1] - u[1] * w[0];
        const double nn = std::sqrt(fi.n[0] * fi.n[0] + fi.n[1] * fi.n[1] + fi.n[2] * fi.n[2]);
        for (int k = 0; k < 3; ++k) {
          fi.n[k] /= std::max(nn, 1e-300);
          fi.c[k] = (p0[k] + p1[k] + p2[k]) / 3;
        }
        vm.GetElementVertices(eb, ev);  // orient the normal out of the body
        double cb[3] = {0, 0, 0};
        for (int v : ev)
          for (int k = 0; k < 3; ++k) cb[k] += vm.GetVertex(v)[k] / ev.Size();
        if ((fi.c[0] - cb[0]) * fi.n[0] + (fi.c[1] - cb[1]) * fi.n[1] + (fi.c[2] - cb[2]) * fi.n[2] < 0)
          for (double& x : fi.n) x = -x;
        fi.size = std::sqrt(std::max(nn, 0.0));
        fi.body_elem = eb;
        bf[f] = fi;
        vm.GetFaceEdges(f, fe, fo);
        for (int ed : fe) ef[ed].push_back(f);
      }
      for (auto& [ed, faces] : ef) {
        if (faces.size() != 2) continue;  // junctions are not classified
        const FaceInfo &A = bf[faces[0]], &B = bf[faces[1]];
        if (vbs[A.body_elem] != vbs[B.body_elem]) continue;
        const double cosn = std::clamp(A.n[0] * B.n[0] + A.n[1] * B.n[1] + A.n[2] * B.n[2], -1.0, 1.0);
        const double turn = std::acos(cosn);
        // convex if B's centroid lies on the body side of A's plane
        const double side = (B.c[0] - A.c[0]) * A.n[0] + (B.c[1] - A.c[1]) * A.n[1] + (B.c[2] - A.c[2]) * A.n[2];
        const double theta = side < 0 ? pi - turn : pi + turn;
        if (theta >= 150.0 * pi / 180.0) continue;
        mfem::Array<int> evx;
        vm.GetEdgeVertices(ed, evx);
        SharpEdge se;
        for (int k = 0; k < 3; ++k) {
          se.a[k] = vm.GetVertex(evx[0])[k];
          se.b[k] = vm.GetVertex(evx[1])[k];
        }
        se.delta = 3 * std::max(A.size, B.size);
        se.angle_deg = theta * 180 / pi;
        se.body = ser_region[A.body_elem];
        sharp.push_back(se);
      }
    }
    auto near_sharp = [&](const std::string& body, const mfem::Vector& x) {
      for (auto& se : sharp) {
        if (se.body != body) continue;
        double t = 0, l2 = 0;
        for (int k = 0; k < 3; ++k) {
          t += (x(k) - se.a[k]) * (se.b[k] - se.a[k]);
          l2 += (se.b[k] - se.a[k]) * (se.b[k] - se.a[k]);
        }
        t = std::clamp(t / std::max(l2, 1e-300), 0.0, 1.0);
        double d2 = 0;
        for (int k = 0; k < 3; ++k) {
          const double q = x(k) - (se.a[k] + t * (se.b[k] - se.a[k]));
          d2 += q * q;
        }
        if (d2 < se.delta * se.delta) return true;
      }
      return false;
    };
    mfem::Vector xq(3);
    for (int f = 0; f < vm.GetNumFaces(); ++f) {
      int e1, e2;
      vm.GetFaceElements(f, &e1, &e2);
      if (e1 < 0 || e2 < 0) continue;
      bool b1 = vbs[e1] >= 0, b2 = vbs[e2] >= 0;
      if (b1 == b2) continue;
      mfem::FaceElementTransformations* FT = vm.GetFaceElementTransformations(f);
      std::string body = ser_region[b1 ? e1 : e2];
      for (int q = 0; q < ir2.GetNPoints(); ++q) {
        FT->SetAllIntPoints(&ir2.IntPoint(q));
        mfem::ElementTransformation& T = b1 ? *FT->Elem2 : *FT->Elem1;
        vA.GetCurl(T, Bv);
        add_bg(T, Bv);
        const double B = Bv.Norml2();
        sc_peak[body] = std::max(sc_peak[body], B);
        FT->Transform(ir2.IntPoint(q), xq);
        if (!near_sharp(body, xq)) sc_peak_regular[body] = std::max(sc_peak_regular[body], B);
      }
    }
    for (auto& [b, v] : sc_peak)
      if (!sc_peak_regular.count(b)) {
        sc_peak_regular[b] = v;
        warnings.push_back(strcat("superconductor '", b, "': every surface point lies within three face sizes of a sharp "
                                  "edge, so the regular peak equals the raw peak (", v, " T); refine its surface mesh"));
      }
    for (size_t i = 0; i < sharp.size() && i < 50; ++i)
      sharp_json.push_back({{"body", sharp[i].body}, {"a_m", {sharp[i].a[0], sharp[i].a[1], sharp[i].a[2]}},
                            {"b_m", {sharp[i].b[0], sharp[i].b[1], sharp[i].b[2]}},
                            {"interior_angle_deg", sharp[i].angle_deg}, {"excluded_radius_m", sharp[i].delta}});
    if (!sharp.empty())
      log(1, strcat("superconductor surfaces: ", sharp.size(), " sharp edge segments excluded from the regular peak"));
  }
  R["coupling"] = {{"Psi_SI_H_T_m2", Psi}, {"Psi_natural_T_m3", Psi / mu0}, {"L_p_H", Lp}, {"L_p_natural_m", Lp / mu0},
                   {"F_SI_T4_H2_m8", F}, {"F_natural_T4_m10", F / (mu0 * mu0)}, {"W_mag_J", W},
                   {"device_radius_m", rmax}, {"device_height_m", zmax - zmin},
                   {"g_factor", (Lp > 0 && W > 0) ? Psi * Psi / (Lp * W * rmax * rmax) / (mu0 * mu0) : 0.0}};
  // the stored energy not defined (a background with a law), or not finite (a law not finite at a law_not_finite state):
  // so is g
  if (bgnl || !std::isfinite(W)) {
    R["coupling"]["W_mag_J"] = nullptr;
    R["coupling"]["g_factor"] = nullptr;
  }
  R["fields"] = {{"B_max_T", peak}, {"by_region_T", by_region}, {"superconductor_surface_T", sc_peak},
                 {"superconductor_surface_regular_T", sc_peak_regular}, {"superconductor_sharp_edges", sharp_json}};
  // ---------------------------------------------------------------- RF surface losses of the pickup
  // As the 2D engine (model.cpp, R["pickup"]["losses"]): for every conductor or superconductor surface region,
  // Gamma = int |H_pick|^2 dA per unit readout current squared over its faces to the field region (H on the field
  // side, with that material's mu; infinity-shell faces excluded). R_eff = R_s(f) Gamma and Q = 2 pi f L_p / R_eff at
  // the scan band edges for surfaces with an `rf` block, and the T/Q budget with each surface's T_K. A
  // magnetoresistive rf block weights R_s by the local static |B| (Gamma_magnetoresistance). On the gathered serial
  // view, identical on every rank. The faces, rule, field-side mu and magnetoresistance weight are shared with the
  // full-wave surface losses (surface_losses3d.hpp).
  if (P.have_pick && Lp > 0) {
    mfem::ParMesh& vm = P.vmesh();
    const mfem::ParGridFunction& vAp = *P.vA_pick();
    const mfem::ParGridFunction* vAl = P.have_lab ? P.vA_lab() : nullptr;
    // the static field where the pickup's operator evaluates the law: none at a state where it is not finite
    const mfem::ParGridFunction* vAl_law = P.static_law_finite ? vAl : nullptr;
    const auto& irs = surface_loss_rule(P.order);
    auto is_rfc = [&](int s2) { return ser_sc(s2) || ser_cond(s2); };
    std::map<std::string, double> gamma, gamma_mr;
    std::map<std::string, std::map<std::string, double>> gamma_by;  // surface -> field-side region -> Gamma part
    std::map<std::string, double> gamma_unc;  // object laws: the first-order data uncertainty of Gamma
    std::map<std::string, const spec::Material*> surf_mat;
    mfem::Vector Bp(3), Bs(3), Bi(3), nor(3);
    auto in_shell = [&](int s2) { return shell.attr > 0 && P.ser_attr[s2] == shell.attr; };
    for (const SurfaceLossFace& lf : surface_loss_faces(vm, is_rfc, in_shell)) {
      const int f = lf.face;
      const int ec = lf.conductor;
      const int ev = lf.field;
      const std::string& body = ser_region[ec];
      const spec::Material* cm = ser_mat[ec];
      surf_mat[body] = cm;
      const spec::Material* fm = ser_mat[ev];
      const double mu_lin = surface_loss_mu(*fm);
      // iron with a static solution: the pickup solve's secant permeability 1/nu(|B_static|), not the initial mu_r
      // (B_static = curl A_lab, plus the background with one)
      const BHLaw* law = nullptr;
      if (fm->kind == spec::MaterialKind::Iron && nonlinear && (vAl || small_signal::object_law(*fm)))
        law = bh_of.at(d.find_region(ser_region[ev])->material);
      mfem::FaceElementTransformations* FT = vm.GetFaceElementTransformations(f);
      for (int q = 0; q < irs.GetNPoints(); ++q) {
        const mfem::IntegrationPoint& ip = irs.IntPoint(q);
        FT->SetAllIntPoints(&ip);
        mfem::ElementTransformation& T = ev == FT->Elem1No ? *FT->Elem1 : *FT->Elem2;
        vAp.GetCurl(T, Bp);
        mfem::CalcOrtho(FT->Jacobian(), nor);
        double mu = mu_lin;
        // an object-form law: the tangential part of H = K B_pick with the pickup's small-signal tensor K (an
        // anisotropic K gives H a normal component where the static field is oblique to the wall), and the first-order
        // data uncertainty of Gamma (the 2D engine's pickup_along: |delta nu_d| <= s nu_d along the static field)
        double H2 = -1.0;
        if (law && small_signal::object_law(*fm)) {
          Bi = 0.0;
          if (vAl_law) vAl_law->GetCurl(T, Bi);
          double bbv[3] = {0.0, 0.0, 0.0};
          if (bgnl) {
            mfem::Vector Bb(3);
            Bb = 0.0;
            add_bg(T, Bb);
            for (int i = 0; i < 3; ++i) bbv[i] = Bb(i);
          }
          double K[3][3];
          small_signal::tensor_3d(*fm, *law, Bi.GetData(), Bi.Norml2(), bgnl ? bbv : nullptr, K);
          const double nn = nor.Norml2();
          double H[3], n[3], Hn = 0.0;
          for (int i = 0; i < 3; ++i) {
            H[i] = K[i][0] * Bp(0) + K[i][1] * Bp(1) + K[i][2] * Bp(2);
            n[i] = nor(i) / nn;
            Hn += H[i] * n[i];
          }
          H2 = H[0] * H[0] + H[1] * H[1] + H[2] * H[2] - Hn * Hn;
          if (small_signal::model_of(*fm) == small_signal::Model::differential) {
            double Bt[3] = {Bi(0) + bbv[0], Bi(1) + bbv[1], Bi(2) + bbv[2]};
            const double b = magnetic::norm3(Bt);
            if (b > 0.0) {
              const double dnu = small_signal::differential_spread(*fm) * law->dHdB(b);
              double eB = 0.0, en = 0.0;
              for (int i = 0; i < 3; ++i) {
                eB += Bt[i] / b * Bp(i);
                en += Bt[i] / b * n[i];
              }
              double cross = 0.0;  // H_t . dH_t with dH = dnu (e . B_pick) e
              for (int i = 0; i < 3; ++i) cross += (H[i] - Hn * n[i]) * dnu * eB * (Bt[i] / b - en * n[i]);
              gamma_unc[body] += 2.0 * std::fabs(cross) / (P.I_pick * P.I_pick) * ip.weight * nn;
            }
          }
        } else if (law && vAl_law) {
          vAl_law->GetCurl(T, Bi);
          if (bgnl) {
            mfem::Vector Bb(3);
            Bb = 0.0;
            add_bg(T, Bb);
            mu = 1.0 / magnetic::secant_nu_3d(law, 0.0, Bi.GetData(), Bi.Norml2(), Bb.GetData());
          } else {
            mu = 1.0 / law->nu(Bi.Norml2());
          }
        }
        const double dG = (H2 >= 0.0 ? H2 / (P.I_pick * P.I_pick)
                                      : (Bp * Bp) / (P.I_pick * P.I_pick * mu * mu)) * ip.weight * nor.Norml2();
        gamma[body] += dG;
        gamma_by[body][ser_region[ev]] += dG;
        if (!cm->rf.mr_model.empty()) {
          Bs = 0.0;
          if (vAl) vAl->GetCurl(T, Bs);
          add_bg(T, Bs);
          gamma_mr[body] += surface_loss_mr_weighted(*cm, Bs.Norml2(), dG);
        }
      }
    }
    json lj = json::object();
    double TQ_lo = 0, TQ_hi = 0;
    bool have_rf = false;
    const double f_lo = d.scan.f_min, f_hi = d.scan.f_max;
    for (auto& [b, G0] : gamma) {
      json e = {{"Gamma", G0}, {"note", "R_eff = R_s(f) * Gamma; Q = 2 pi f L_p / R_eff"},
                {"Gamma_by_field_region", gamma_by[b]}};  // where the loss sits: cavity, slit gap, port, ...
      if (object_laws) e["Gamma_data_uncertainty"] = gamma_unc[b];
      const spec::Material* mt = surf_mat[b];
      double G = G0;
      if (!mt->rf.mr_model.empty()) {
        G = gamma_mr[b];
        e["Gamma_magnetoresistance"] = G;
        e["note"] = "R_eff = R_s(f) * Gamma_magnetoresistance (R_s weighted by the local static field); "
                    "Q = 2 pi f L_p / R_eff";
      }
      if (!mt->rf.model.empty()) {
        have_rf = true;
        const double Rl = mt->rf.Rs(f_lo) * G, Rh = mt->rf.Rs(f_hi) * G;
        const double Ql = 2 * M_PI * f_lo * Lp / Rl, Qh = 2 * M_PI * f_hi * Lp / Rh;
        e["R_eff_ohm"] = {{"f_min", Rl}, {"f_max", Rh}};
        e["Q"] = {{"f_min", Ql}, {"f_max", Qh}};
        e["T_K"] = mt->rf.T_K;
        e["T_over_Q_K"] = {{"f_min", mt->rf.T_K / Ql}, {"f_max", mt->rf.T_K / Qh}};
        TQ_lo += mt->rf.T_K / Ql;
        TQ_hi += mt->rf.T_K / Qh;
      }
      lj[b] = e;
    }
    json losses = {{"surfaces", lj}};
    if (have_rf) {
      losses["T_over_Q_total_K"] = {{"f_min", TQ_lo}, {"f_max", TQ_hi}};
      json cmp = json::array();
      for (auto& bm : d.benchmarks)
        cmp.push_back({{"benchmark", bm.name}, {"T_over_Q_K", bm.T / bm.Q},
                       {"computed_over_benchmark", {{"f_min", TQ_lo / (bm.T / bm.Q)}, {"f_max", TQ_hi / (bm.T / bm.Q)}}}});
      losses["vs_benchmarks"] = cmp;
      losses["note"] = "only surfaces with rf loss data are included; materials without an rf block are lossless here";
    }
    losses["engine"] = "3D: surface integral of the pickup field over the conductor faces";
    R["pickup"]["losses"] = losses;
    std::set<std::string> rf_ignored;
    for (auto& g : d.regions) {
      const spec::Material& gm = d.materials.at(g.material);
      if (!gm.rf.model.empty() && gm.kind != spec::MaterialKind::Superconductor &&
          gm.kind != spec::MaterialKind::Conductor)
        rf_ignored.insert(g.material);
    }
    for (auto& name : rf_ignored)
      warnings.push_back(strcat("material '", name, "' has an rf block but is not a conductor or superconductor: ",
                                "pickup.losses counts only conductor and superconductor surfaces, so it has no loss"));
  }
  if (static_json.contains("forces")) R["forces"] = static_json["forces"];
  R["geometry"] = {{"A_cold_m2", A_cold}, {"iron_mass_kg", iron_kg}};
  // field limits for the cost options (as in 2D): superconductor wall (regular peak) and winding peak
  double sc_wall = 0, wind_peak = 0;
  for (auto& [k2, v] : sc_peak_regular) sc_wall = std::max(sc_wall, v);
  for (auto& w : d.windings)
    if (by_region.count(w.region)) wind_peak = std::max(wind_peak, by_region[w.region]);
  const double sc_cap = d.cost.sc_wall_cap, b_cap = d.cost.B_peak_cap;
  auto caps_json = [&](double scale) {
    json j = json::object();
    double viol = 0;
    if (sc_cap > 0) {
      j["sc_wall_T"] = scale * sc_wall;
      j["sc_wall_cap_T"] = sc_cap;
      viol = std::max(viol, scale * sc_wall / sc_cap - 1);
    }
    if (b_cap > 0) {
      j["winding_peak_T"] = scale * wind_peak;
      j["B_peak_cap_T"] = b_cap;
      viol = std::max(viol, scale * wind_peak / b_cap - 1);
    }
    if (sc_cap > 0 || b_cap > 0) {
      j["violation"] = std::max(viol, 0.0);
      j["ok"] = viol <= 0;
    }
    return j;
  };
  const bool fixed_sources =
      std::any_of(d.superconductors.begin(), d.superconductors.end(),
                  [](auto& sc) { return sc.azimuthal.value != 0.0 || sc.poloidal.value != 0.0; }) ||
      std::any_of(d.circuits.begin(), d.circuits.end(), [](auto& c) { return c.flux_linkage != 0.0; }) ||
      static_cast<bool>(P.bg);
  json bench = json::array();
  for (auto& b : d.benchmarks) {
    auto req = scan::F_required(b, d.scan);
    json bj = {{"name", b.name}, {"Q", b.Q}, {"T_K", b.T}, {"eta_A", b.eta_A}, {"F_req_SI", req.F_SI},
               {"F_req_natural_T4_m10", req.F_nat}, {"g_min_GeV", req.g_min_GeV}};
    if (F > 0) {
      double s = std::pow(req.F_SI / F, 0.25);
      const double Wr = s * s * W;
      bj["amplitude_scale"] = s;
      bj["F_over_F_req"] = F / req.F_SI;
      bj["W_mag_at_req_J"] = Wr;
      if (bgnl) bj["W_mag_at_req_J"] = nullptr;  // no stored energy, hence none at the required amplitude
      bj["B_max_at_req_T"] = s * peak;
      json scp = json::object(), scr = json::object();
      for (auto& [k2, v] : sc_peak) scp[k2] = s * v;
      for (auto& [k2, v] : sc_peak_regular) scr[k2] = s * v;
      bj["superconductor_surface_at_req_T"] = scp;
      bj["superconductor_surface_regular_at_req_T"] = scr;
      if (sc_cap > 0 || b_cap > 0) bj["caps_at_req"] = caps_json(s);
      if (bgnl) {
        // the cost model is a function of the stored energy at the requirement
        bj["cost"] = nullptr;
        bj["cost_note"] = strcat("not defined (", model::codes::static_energy_undefined,
                                 "): the cost model needs the stored magnetic energy at the requirement, which a design "
                                 "with a background field and a nonlinear magnetic law does not have");
      } else {
        bj["cost"] = cost::evaluate(d.cost, Wr, A_cold, iron_kg).to_json();
      }
      if (iron_kg == 0 && !bgnl) {
        const double l = cost::optimal_scale(d.cost, Wr, A_cold);
        auto copt = cost::evaluate(d.cost, Wr / (l * l), A_cold * l * l, 0);
        const double fs = s * std::pow(l, -2.5);  // field scale at the cost-optimal size
        json sco = json::object();
        for (auto& [k2, v] : sc_peak_regular) sco[k2] = fs * v;
        bj["cost_optimal_size"] = {{"length_scale", l},
                                   {"device_radius_m", rmax * l},
                                   {"B_max_T", fs * peak},
                                   {"superconductor_surface_regular_T", sco},
                                   {"W_mag_J", Wr / (l * l)},
                                   {"cost", copt.to_json()}};
        if (sc_cap > 0 || b_cap > 0) bj["cost_optimal_size"]["caps"] = caps_json(fs);
      }
      if (bgnl) {
        bj["note"] = "iron is nonlinear and a background field does not scale with the winding currents: amplitude "
                     "scaling is a first estimate; rescale the sources and re-solve";
      } else if (nonlinear) {
        bj["note"] = "iron is nonlinear: amplitude scaling is a first estimate; rescale the sources and re-solve";
      } else if (fixed_sources) {
        bj["note"] = "fixed fluxes, prescribed superconductor currents or persistent-circuit linkages do not scale "
                     "with the winding currents: amplitude scaling is approximate";
      }
    }
    bench.push_back(bj);
  }
  R["benchmarks"] = bench;
  R["mesh"] = {{"elements", nser}, {"order", P.order}, {"mpi_ranks", P.nranks}, {"dofs", fes.GlobalTrueVSize()}, {"info", P.mesh_info}};
  R["solver"] = {{"pcg_iterations_total", total_its}, {"max_relative_residual", max_rel_res},
                {"mpi_ranks", P.nranks}, {"hypre_device", hypre_device_label()}, {"options", so.to_json(kappa)},
                {"solves", solve_log}};
  if (!body_constraint_solves.empty()) R["solver"]["body_constraint_solves"] = body_constraint_solves;
  R["warnings"] = warnings;
  {  // the design's findings, then this solve's (a re-solve, such as an adaptive cycle, starts from the design's)
    std::vector<spec::EmFinding> all = d.findings;
    all.insert(all.end(), run_sink.findings.begin(), run_sink.findings.end());
    spec::write_findings(R, all);
  }
  R["design"] = {{"name", d.name}, {"parameters", d.parameters}, {"symmetry", "3d"}};
  R["version"] = kVersion;
  lap("post_s");
  timing["total_s"] = timer.seconds();
  R["timing"] = timing;
  results_ = R;
  electrostatics_analysis(o);  // 3D electrostatics (cpp/src/model3d_electro.cpp)
  mechanics_thermal_analysis(o);  // 3D mechanics and conduction (cpp/src/model3d_mech.cpp)
}

std::vector<Model3D::Sample> Model3D::sample(const std::vector<double>& x, const std::vector<double>& y,
                                             const std::vector<double>& z) const {
  AXMP_REQUIRE(p_->have_lab, "solve the model before sampling");
  const Impl& P = *p_;
  const int n = static_cast<int>(x.size());
  mfem::DenseMatrix pts(3, n);
  // points beyond the shell's inner radius are physical points of the exterior: map them to the
  // computational shell (rho = R2 - R1 (R2 - R1)/rho') and transform B as a 2-form
  std::vector<double> fmap(n, 0.0), rmap(n, 0.0);
  for (int i = 0; i < n; ++i) {
    double p[3] = {x[i], y[i], z[i]};
    if (P.sh_attr > 0) {
      double d[3] = {p[0] - P.sh_c[0], p[1] - P.sh_c[1], p[2] - P.sh_c[2]};
      const double rp = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
      if (rp > P.sh_R1) {
        const double rc = P.sh_R2 - P.sh_R1 * (P.sh_R2 - P.sh_R1) / rp;
        for (int k = 0; k < 3; ++k) p[k] = P.sh_c[k] + d[k] * rc / rp;
        fmap[i] = rp;
        rmap[i] = rc;
      }
    }
    for (int k = 0; k < 3; ++k) pts(k, i) = p[k];
  }
  mfem::Array<int> eid;
  mfem::Array<mfem::IntegrationPoint> ips;
  P.vmesh().FindPoints(pts, eid, ips, false);
  std::vector<Sample> out(n);
  mfem::Vector Bv(3);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  auto phys = [&](int i, double B[3]) {
    if (fmap[i] <= 0) return;
    const double f = fmap[i], rho = rmap[i], fp = f / (P.sh_R2 - rho);
    double r[3] = {pts(0, i) - P.sh_c[0], pts(1, i) - P.sh_c[1], pts(2, i) - P.sh_c[2]};
    const double rn = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    for (double& v : r) v /= rn;
    const double br = B[0] * r[0] + B[1] * r[1] + B[2] * r[2];
    const double sr = (rho / f) * (rho / f), st = rho / (f * fp);
    for (int k = 0; k < 3; ++k) B[k] = br * r[k] * sr + (B[k] - br * r[k]) * st;
  };
  const std::vector<int>& vbs = P.vbody_static();
  for (int i = 0; i < n; ++i) {
    if (eid[i] < 0) {
      for (int k = 0; k < 3; ++k) out[i].B[k] = out[i].pB[k] = nan;
      continue;
    }
    // inside a superconductor the field is zero (B and the pickup's field), as the axisymmetric engine samples it and
    // the scene leaves it out; the discrete field there is round-off, or with a background its interpolation error
    if (static_cast<size_t>(eid[i]) < vbs.size() && vbs[eid[i]] >= 0) {
      out[i].region = P.vmesh().GetAttribute(eid[i]);
      continue;
    }
    mfem::ElementTransformation* T = P.vmesh().GetElementTransformation(eid[i]);
    T->SetIntPoint(&ips[i]);
    P.vA_lab()->GetCurl(*T, Bv);
    for (int k = 0; k < 3; ++k) out[i].B[k] = Bv(k);
    phys(i, out[i].B);
    if (P.bg) {  // background at the physical point
      mfem::Vector xp(3);
      xp(0) = x[i];
      xp(1) = y[i];
      xp(2) = z[i];
      double bb[3];
      P.bg_at(xp, bb);
      for (int k = 0; k < 3; ++k) out[i].B[k] += bb[k];
    }
    if (P.have_pick) {
      P.vA_pick()->GetCurl(*T, Bv);
      for (int k = 0; k < 3; ++k) out[i].pB[k] = Bv(k) / P.I_pick;
      phys(i, out[i].pB);
    }
    out[i].region = P.vmesh().GetAttribute(eid[i]);
  }
  return out;
}

json scene_f32(const std::vector<double>& v, int cols);
json scene_u32(const std::vector<uint32_t>& v, int cols);

// 3D scene (docs/scene_format.md, "symmetry": "3d"): region boundary surfaces with the surface |B|
// (vacuum side) and an exact slice of the mesh by the plane y = y0 with field quantities.
json Model3D::scene(const SceneOptions& o) const {
  AXMP_REQUIRE(p_->have_lab, "solve the model before building a scene");
  const Impl& P = *p_;
  mfem::ParMesh& m = P.vmesh();
  const int ne = m.GetNE();
  const int shell_attr = P.mesh_info.value("shell_attr", -1);
  auto skip_region = [&](int attr) {
    const std::string& r = P.region_of_attr.count(attr) ? P.region_of_attr.at(attr) : std::string("air");
    return r == "air" || r == "infinity_shell" || attr == shell_attr;
  };
  auto role_of = [&](const std::string& reg) -> std::string {
    const spec::Region* g = d_.find_region(reg);
    if (!g) return "vacuum";
    for (auto& w : d_.windings)
      if (w.region == reg) return "winding";
    if (d_.pickup && d_.pickup->port == reg) return "port";
    const spec::Material& mat = d_.materials.at(g->material);
    switch (mat.kind) {
      case spec::MaterialKind::Superconductor: return "superconductor";
      case spec::MaterialKind::Iron: return spec::material_kind_label(mat);  // "soft_magnetic" or "iron", as written
      case spec::MaterialKind::Conductor: return "conductor";
      case spec::MaterialKind::Linear: return "magnetic";
      default: return "vacuum";
    }
  };
  auto eliminated = [&](int e) { return P.vbody_static()[e] >= 0; };  // superconductor interiors: B = 0
  // field at an element-reference point
  mfem::Vector Bv(3);
  const bool rf = P.fw_scene_f > 0 && P.vE_re();
  double rfE = 0, rfB = 0;  // RF |E| and |B| at the last field_at point
  auto field_at = [&](int e, const mfem::IntegrationPoint& ip, double& B, double& pB, double Bc[3]) {
    mfem::ElementTransformation* T = m.GetElementTransformation(e);
    T->SetIntPoint(&ip);
    if (rf) {
      mfem::Vector a(3), b(3), ca(3), cb(3);
      P.vE_re()->GetVectorValue(*T, ip, a);
      P.vE_im()->GetVectorValue(*T, ip, b);
      P.vE_re()->GetCurl(*T, ca);
      P.vE_im()->GetCurl(*T, cb);
      rfE = std::sqrt(a * a + b * b);
      rfB = std::sqrt(ca * ca + cb * cb) / (2 * pi * P.fw_scene_f);
    }
    P.vA_lab()->GetCurl(*T, Bv);
    if (P.bg && !(P.sh_attr > 0 && T->Attribute == P.sh_attr)) {
      mfem::Vector xp(3);
      T->Transform(ip, xp);
      double bb[3];
      P.bg_at(xp, bb);
      for (int k = 0; k < 3; ++k) Bv(k) += bb[k];
    }
    B = Bv.Norml2();
    for (int k = 0; k < 3; ++k) Bc[k] = Bv(k);
    pB = 0;
    if (P.have_pick) {
      P.vA_pick()->GetCurl(*T, Bv);
      pB = Bv.Norml2() / P.I_pick;
    }
  };
  double bb[6] = {1e300, 1e300, 1e300, -1e300, -1e300, -1e300};
  // ---- region surfaces
  std::map<int, std::vector<int>> faces_of;  // attr -> faces (signed: side 1 or 2 encoded below)
  struct SideFace {
    int face, side;
  };
  std::map<int, std::vector<SideFace>> sf;
  for (int f = 0; f < m.GetNumFaces(); ++f) {
    int e1, e2;
    m.GetFaceElements(f, &e1, &e2);
    const int a1 = e1 >= 0 ? m.GetAttribute(e1) : -1, a2 = e2 >= 0 ? m.GetAttribute(e2) : -1;
    if (a1 == a2) continue;
    if (e1 >= 0 && !skip_region(a1)) sf[a1].push_back({f, 1});
    if (e2 >= 0 && !skip_region(a2)) sf[a2].push_back({f, 2});
  }
  json regions = json::array();
  for (auto& [attr, list] : sf) {
    const std::string name = P.region_of_attr.at(attr);
    std::map<int, int> local;
    std::vector<double> V, Bsum, cnt;
    std::vector<uint32_t> T;
    mfem::Array<int> fv;
    for (auto [f, side] : list) {
      int e1, e2;
      m.GetFaceElements(f, &e1, &e2);
      const int es = side == 1 ? e1 : e2, eo = side == 1 ? e2 : e1;
      // evaluate on the outside element unless it is absent or an eliminated superconductor
      const int ev = (eo >= 0 && !eliminated(eo)) ? eo : es;
      const int evside = ev == e1 ? 1 : 2;
      m.GetFaceVertices(f, fv);
      // outward orientation from the region element es
      const double *p0 = m.GetVertex(fv[0]), *p1 = m.GetVertex(fv[1]), *p2 = m.GetVertex(fv[2]);
      double nrm[3] = {(p1[1] - p0[1]) * (p2[2] - p0[2]) - (p1[2] - p0[2]) * (p2[1] - p0[1]),
                       (p1[2] - p0[2]) * (p2[0] - p0[0]) - (p1[0] - p0[0]) * (p2[2] - p0[2]),
                       (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])};
      mfem::Array<int> ev_v;
      m.GetElementVertices(es, ev_v);
      double c[3] = {0, 0, 0};
      for (int v : ev_v)
        for (int k = 0; k < 3; ++k) c[k] += m.GetVertex(v)[k] / ev_v.Size();
      const double dot = nrm[0] * (p0[0] - c[0]) + nrm[1] * (p0[1] - c[1]) + nrm[2] * (p0[2] - c[2]);
      int order3[3] = {0, 1, 2};
      if (dot < 0) std::swap(order3[1], order3[2]);
      mfem::FaceElementTransformations* FT = m.GetFaceElementTransformations(f);
      static const double fx[3][2] = {{0, 0}, {1, 0}, {0, 1}};
      for (int q : order3) {
        const int v = fv[q];
        auto it = local.find(v);
        int li;
        if (it == local.end()) {
          li = static_cast<int>(local.size());
          local[v] = li;
          const double* x = m.GetVertex(v);
          for (int k = 0; k < 3; ++k) {
            V.push_back(x[k]);
            bb[k] = std::min(bb[k], x[k]);
            bb[3 + k] = std::max(bb[3 + k], x[k]);
          }
          Bsum.push_back(0.0);
          cnt.push_back(0.0);
        } else {
          li = it->second;
        }
        mfem::IntegrationPoint ipf;
        ipf.Set2(fx[q][0], fx[q][1]);
        FT->SetAllIntPoints(&ipf);
        const mfem::IntegrationPoint& eip = evside == 1 ? FT->GetElement1IntPoint() : FT->GetElement2IntPoint();
        double B, pB, Bc[3];
        field_at(ev, eip, B, pB, Bc);
        Bsum[li] += B;
        cnt[li] += 1;
        T.push_back(static_cast<uint32_t>(li));
      }
    }
    for (size_t i = 0; i < Bsum.size(); ++i) Bsum[i] /= std::max(cnt[i], 1.0);
    const spec::Region* g = d_.find_region(name);
    regions.push_back({{"name", name}, {"role", role_of(name)}, {"material", g ? g->material : "vacuum"},
                       {"surface", {{"vertices", scene_f32(V, 3)}, {"indices", scene_u32(T, 3)},
                                    {"Bmag", scene_f32(Bsum, 1)}}}});
  }
  // ---- quarter cutaway: the quadrant {x > xc, y < yc} is removed; each exposed half-plane carries a slice
  // (exact intersection with the tetrahedra), clipped to a window around the device. Superconductor
  // interiors (B = 0) are kept as material patches (quantity values NaN).
  const double xc = 0.5 * (bb[0] + bb[3]), yc = 0.5 * (bb[1] + bb[4]);
  const double Lw = std::max({bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2]});
  double win[6];
  for (int k = 0; k < 3; ++k) {
    win[k] = bb[k] - 0.03 * Lw;
    win[3 + k] = bb[3 + k] + 0.03 * Lw;
  }
  struct SVtx {
    double x[3];
    double B, Bc[3], pB, rE = 0, rB = 0;  // static |B|, components, pickup |B| per A, RF |E| and |B| per A
  };
  auto make_slice = [&](int axis, double off, int haxis, double hsign, double hval) {
    // plane x[axis] = off; keep hsign * (x[haxis] - hval) >= 0 and the window box
    std::vector<double> V, qB, qBx, qBy, qBz, qpB, qrE, qrB;
    std::vector<double> qSec, qDif, qMM;  // iron scalars, written only for designs with an iron region
    std::map<const BHLaw*, double> Jsat;
    for (const BHLaw* law : P.elem_bh)
      if (law && !Jsat.count(law)) Jsat[law] = law_J_saturation_T(*law);
    const bool has_iron = !Jsat.empty();
    std::vector<uint32_t> T, Ra;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    mfem::Array<int> vv;
    static const double rv[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int e = 0; e < ne; ++e) {
      const int attr = m.GetAttribute(e);
      if (attr == shell_attr) continue;
      m.GetElementVertices(e, vv);
      double dv[4];
      bool pos[4];
      int npos = 0;
      for (int k = 0; k < 4; ++k) {
        dv[k] = m.GetVertex(vv[k])[axis] - off;
        npos += (pos[k] = dv[k] >= 0);
      }
      if (npos == 0 || npos == 4) continue;
      const bool sc_el = eliminated(e);
      std::vector<SVtx> poly;
      for (int a = 0; a < 4; ++a)
        for (int b = a + 1; b < 4; ++b) {
          if (pos[a] == pos[b]) continue;
          const double t = dv[a] / (dv[a] - dv[b]);
          SVtx sv{};
          const double* xa = m.GetVertex(vv[a]);
          const double* xb = m.GetVertex(vv[b]);
          for (int k = 0; k < 3; ++k) sv.x[k] = xa[k] + t * (xb[k] - xa[k]);
          if (sc_el) {
            sv.B = sv.pB = sv.rE = sv.rB = nan;
            sv.Bc[0] = sv.Bc[1] = sv.Bc[2] = nan;
          } else {
            mfem::IntegrationPoint ip;
            ip.Set3(rv[a][0] + t * (rv[b][0] - rv[a][0]), rv[a][1] + t * (rv[b][1] - rv[a][1]),
                    rv[a][2] + t * (rv[b][2] - rv[a][2]));
            field_at(e, ip, sv.B, sv.pB, sv.Bc);
            sv.rE = rfE;
            sv.rB = rfB;
          }
          poly.push_back(sv);
        }
      // order around the centroid in the plane
      const int u1 = (axis + 1) % 3, u2 = (axis + 2) % 3;
      double c1 = 0, c2 = 0;
      for (auto& p : poly) c1 += p.x[u1] / poly.size(), c2 += p.x[u2] / poly.size();
      std::sort(poly.begin(), poly.end(), [&](const SVtx& A, const SVtx& B) {
        return std::atan2(A.x[u2] - c2, A.x[u1] - c1) < std::atan2(B.x[u2] - c2, B.x[u1] - c1);
      });
      // clip against the half-plane and the window (Sutherland-Hodgman, all constraints axis aligned)
      auto clipc = [&](int ax, double val, double sg) {
        std::vector<SVtx> o2;
        for (size_t a = 0; a < poly.size(); ++a) {
          const SVtx& P = poly[a];
          const SVtx& Q = poly[(a + 1) % poly.size()];
          const double fp = sg * (P.x[ax] - val), fq = sg * (Q.x[ax] - val);
          if (fp >= 0) o2.push_back(P);
          if ((fp >= 0) != (fq >= 0)) {
            const double tt = fp / (fp - fq);
            SVtx R{};
            for (int k = 0; k < 3; ++k) R.x[k] = P.x[k] + tt * (Q.x[k] - P.x[k]);
            R.B = P.B + tt * (Q.B - P.B);
            R.pB = P.pB + tt * (Q.pB - P.pB);
            R.rE = P.rE + tt * (Q.rE - P.rE);
            R.rB = P.rB + tt * (Q.rB - P.rB);
            for (int k = 0; k < 3; ++k) R.Bc[k] = P.Bc[k] + tt * (Q.Bc[k] - P.Bc[k]);
            o2.push_back(R);
          }
        }
        poly.swap(o2);
      };
      clipc(haxis, hval, hsign);
      for (int k = 0; k < 3 && !poly.empty(); ++k) {
        if (k == axis) continue;
        clipc(k, win[k], 1.0);
        if (!poly.empty()) clipc(k, win[3 + k], -1.0);
      }
      if (poly.size() < 3) continue;
      const uint32_t base = static_cast<uint32_t>(V.size() / 3);
      for (auto& p : poly) {
        for (int k = 0; k < 3; ++k) V.push_back(p.x[k]);
        qB.push_back(p.B);
        qBx.push_back(p.Bc[0]);
        qBy.push_back(p.Bc[1]);
        qBz.push_back(p.Bc[2]);
        qpB.push_back(p.pB);
        qrE.push_back(p.rE);
        qrB.push_back(p.rB);
        if (has_iron) {
          const BHLaw* law = P.elem_bh[e];
          if (law && !sc_el) {
            const LawScalars ls = law_scalars(*law, Jsat.at(law), p.B);
            qSec.push_back(ls.mu_r_secant);
            qDif.push_back(ls.mu_r_differential);
            qMM.push_back(ls.M_over_Msat);
          } else {
            qSec.push_back(nan);
            qDif.push_back(nan);
            qMM.push_back(nan);
          }
        }
      }
      for (size_t k = 1; k + 1 < poly.size(); ++k) {
        T.push_back(base);
        T.push_back(base + static_cast<uint32_t>(k));
        T.push_back(base + static_cast<uint32_t>(k + 1));
        Ra.push_back(static_cast<uint32_t>(attr));
      }
    }
    auto range = [](const std::vector<double>& v) {
      double a = 1e300, b = -1e300;
      for (double x : v)
        if (std::isfinite(x)) a = std::min(a, x), b = std::max(b, x);
      return a <= b ? json::array({a, b}) : json::array({0, 0});
    };
    json n = json::array({0, 0, 0});
    n[axis] = 1;
    json q = {{"Bmag", scene_f32(qB, 1)}, {"Bx", scene_f32(qBx, 1)}, {"By", scene_f32(qBy, 1)}, {"Bz", scene_f32(qBz, 1)}};
    json ranges = {{"Bmag", range(qB)}, {"Bx", range(qBx)}, {"By", range(qBy)}, {"Bz", range(qBz)}};
    json units = {{"Bmag", "T"}, {"Bx", "T"}, {"By", "T"}, {"Bz", "T"}, {"pickup_Bmag", "T/A"}};
    if (P.have_pick) {
      q["pickup_Bmag"] = scene_f32(qpB, 1);
      ranges["pickup_Bmag"] = range(qpB);
    }
    if (rf) {
      q["rf_Emag"] = scene_f32(qrE, 1);
      q["rf_Bmag"] = scene_f32(qrB, 1);
      ranges["rf_Emag"] = range(qrE);
      ranges["rf_Bmag"] = range(qrB);
      units["rf_Emag"] = "V/(m A)";
      units["rf_Bmag"] = "T/A";
    }
    if (has_iron) {
      q["mu_r_secant"] = scene_f32(qSec, 1);
      q["mu_r_differential"] = scene_f32(qDif, 1);
      q["M_over_Msat"] = scene_f32(qMM, 1);
      ranges["mu_r_secant"] = range(qSec);
      ranges["mu_r_differential"] = range(qDif);
      ranges["M_over_Msat"] = range(qMM);
      units["mu_r_secant"] = units["mu_r_differential"] = units["M_over_Msat"] = "1";
    }
    json sl = {{"plane", {{"normal", n}, {"offset", off}}}, {"vertices", scene_f32(V, 3)},
               {"indices", scene_u32(T, 3)}, {"region_attr", scene_u32(Ra, 1)}, {"quantities", q},
               {"ranges", ranges}, {"units", units}};
    if (rf) sl["rf_frequency_Hz"] = P.fw_scene_f;
    return sl;
  };
  json attr_names = json::object();
  for (auto& [a, n] : P.region_of_attr) attr_names[std::to_string(a)] = n;
  json scene = {{"schema", "axionmultiphysics.scene/1"},
                {"name", d_.name},
                {"symmetry", "3d"},
                {"units", "m"},
                {"extent3", {{"min", {bb[0], bb[1], bb[2]}}, {"max", {bb[3], bb[4], bb[5]}}}},
                {"cutaway", {{"center", {xc, yc}}, {"removed", "x > xc and y < yc"}}},
                {"attr_names", attr_names},
                {"regions", regions}};
  if (o.fields) {
    // half-plane y = yc with x >= xc, and half-plane x = xc with y <= yc
    scene["slices"] = json::array({make_slice(1, yc, 0, 1.0, xc), make_slice(0, xc, 1, -1.0, yc)});
  }
  json summary = json::object();
  for (const char* k : {"coupling", "fields", "benchmarks", "geometry", "pickup", "warnings"})
    if (results_.contains(k)) summary[k] = results_[k];
  scene["summary"] = summary;
  scene["design"] = d_.source;
  return scene;
}

void Model3D::write_paraview(const std::string& dir) const {
  const bool loaded = !p_->pmesh;  // a loaded solution has only the serial view
  mfem::ParaViewDataCollection dc("fields", loaded ? p_->view_mesh.get() : p_->pmesh.get());
  dc.SetPrefixPath(dir);
  dc.SetLevelsOfDetail(p_->order);
  dc.SetHighOrderOutput(true);
  dc.RegisterField("A_lab", const_cast<mfem::ParGridFunction*>(loaded ? p_->vA_lab() : p_->A_lab.get()));
  if (p_->have_pick)
    dc.RegisterField("A_pickup", const_cast<mfem::ParGridFunction*>(loaded ? p_->vA_pick() : p_->A_pick.get()));
  dc.SetCycle(0);
  dc.SetTime(0.0);
  dc.Save();
}

void Model3D::save(const std::string& dir) const {
  AXMP_REQUIRE(p_->have_lab, "solve the model before saving it");
  const Impl& P = *p_;
  if (P.rank != 0) return;  // the gathered view is identical on every rank
  std::filesystem::create_directories(dir);
  {
    std::ofstream f(dir + "/mesh.mesh");
    f.precision(17);
    P.serial->Print(f);
  }
  // fields on the serial mesh: the view has the serial element and vertex order, so the element-wise
  // interpolation reproduces them exactly
  mfem::FiniteElementSpace sf(P.serial.get(), P.fec.get());
  std::vector<int> ident(P.serial->GetNE());
  std::iota(ident.begin(), ident.end(), 0);
  auto put = [&](const mfem::ParGridFunction* g, const std::string& name) {
    mfem::GridFunction s(&sf);
    SerialFieldCoefficient c(P.vmesh(), *g, ident);
    s.ProjectCoefficient(c);
    std::ofstream f(dir + "/" + name);
    f.precision(17);
    s.Save(f);
  };
  put(P.vA_lab(), "A_lab.gf");
  if (P.have_pick) put(P.vA_pick(), "A_pick.gf");
  json roa = json::array();
  for (auto& [a, n] : P.region_of_attr) roa.push_back({a, n});
  json st = {{"format", "axionmultiphysics.fields3d/1"}, {"design", d_.source}, {"order", P.order},
             {"have_pick", P.have_pick}, {"I_pick", P.I_pick}, {"region_of_attr", roa},
             {"body_static", P.vbody_static()}, {"mesh_info", P.mesh_info},
             {"shell", {{"attr", P.sh_attr}, {"R1", P.sh_R1}, {"R2", P.sh_R2},
                        {"center", {P.sh_c[0], P.sh_c[1], P.sh_c[2]}}}},
             {"results", results_}};
  std::ofstream(dir + "/state.json") << st.dump();
}

std::unique_ptr<Model3D> Model3D::load(const std::string& dir) {
  ensure_mpi();
  std::ifstream sfile(dir + "/state.json");
  AXMP_REQUIRE(sfile.good(), "no saved 3D solution in '" + dir + "' (state.json missing)", "",
              "Save one with `axmp solve design.json --save` or Results3D.save().");
  const json st = json::parse(sfile);
  AXMP_REQUIRE(st.value("format", "") == "axionmultiphysics.fields3d/1", "unknown saved-solution format in '" + dir + "'");
  auto m = std::make_unique<Model3D>(spec::parse_design(st["design"]));
  Impl& P = *m->p_;
  {
    std::ifstream f(dir + "/mesh.mesh");
    P.serial = std::make_unique<mfem::Mesh>(f, 1, 0, false);  // exactly as written (no reordering)
  }
  P.order = st["order"];
  P.fec = std::make_unique<mfem::ND_FECollection>(P.order, 3);
  P.view_mesh = std::make_unique<mfem::ParMesh>(MPI_COMM_SELF, *P.serial);
  P.view_fes = std::make_unique<mfem::ParFiniteElementSpace>(P.view_mesh.get(), P.fec.get());
  std::vector<int> ident(P.serial->GetNE());
  std::iota(ident.begin(), ident.end(), 0);
  auto get = [&](const std::string& name) {
    std::ifstream f(dir + "/" + name);
    AXMP_REQUIRE(f.good(), "saved solution: missing " + name);
    mfem::GridFunction g(P.serial.get(), f);
    auto v = std::make_unique<mfem::ParGridFunction>(P.view_fes.get());
    SerialFieldCoefficient c(*P.serial, g, ident);
    v->ProjectCoefficient(c);
    return v;
  };
  P.view_A_lab = get("A_lab.gf");
  P.have_lab = true;
  P.have_pick = st["have_pick"];
  if (P.have_pick) P.view_A_pick = get("A_pick.gf");
  P.I_pick = st["I_pick"];
  for (auto& e : st["region_of_attr"]) {
    P.region_of_attr[e[0].get<int>()] = e[1].get<std::string>();
    P.attr_of_region[e[1].get<std::string>()] = e[0].get<int>();
  }
  P.view_body_static = st["body_static"].get<std::vector<int>>();
  P.mesh_info = st["mesh_info"];
  P.sh_attr = st["shell"]["attr"];
  P.sh_R1 = st["shell"]["R1"];
  P.sh_R2 = st["shell"]["R2"];
  for (int i = 0; i < 3; ++i) P.sh_c[i] = st["shell"]["center"][i];
  if (!m->d_.background.type.empty()) P.bg = std::make_unique<BackgroundField>(m->d_.background);
  m->results_ = st["results"];
  // a static nonlinear solve that ended at a partial drive factor saved its state at that factor: the background
  // is added at the same factor (static.nonlinear.state_factor; 1 otherwise)
  {
    const json& r = m->results_;
    if (r.contains("static") && r["static"].is_object() && r["static"].contains("nonlinear") &&
        r["static"]["nonlinear"].is_object())
      P.bg_scale = r["static"]["nonlinear"].value("state_factor", 1.0);
  }
  return m;
}

int mpi_rank() {
  int inited = 0, rank = 0;
  MPI_Initialized(&inited);
  if (inited) MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  return rank;
}

void mpi_barrier() {
  int inited = 0;
  MPI_Initialized(&inited);
  if (inited) MPI_Barrier(MPI_COMM_WORLD);
}

json mesh_any(const json& doc, const SolveOptions& o) {
  auto d = spec::parse_design(doc);
  if (d.symmetry != "3d" && d.symmetry != "xsec" && !d.mesh.file.empty())  // 2D imported mesh: nothing to mesh
    return {{"ok", true}, {"symmetry", d.symmetry}, {"mesh", d.mesh.file}, {"mesher_info", d.mesh.info_file},
            {"note", "imported mesh (mesh.file): no meshing"}};
  json out = {{"ok", true}};
  if (d.symmetry == "3d") {
    Model3D m(std::move(d));
    SolveOptions om = o;
    om.mesh_only = true;
    m.run(om);
    out["symmetry"] = "3d";
    out["mesh"] = m.results()["mesh"]["file"];
    out["mesher_input"] = o.workdir + "/mesh3d_in.json";
    out["mesher_info"] = o.workdir + "/mesh3d_info.json";
    const json& minfo = m.results().at("mesh").at("info");
    if (minfo.contains("curved_elements_invalid")) out["curved_elements_invalid"] = minfo.at("curved_elements_invalid");
    if (!m.results().value("warnings", json::array()).empty()) out["warnings"] = m.results().at("warnings");
    return out;
  }
  AxiModel m(std::move(d));
  m.mesh(o);
  out["symmetry"] = "axisymmetric";
  out["mesh"] = o.workdir + "/mesh.msh";
  out["mesher_input"] = o.workdir + "/mesh_in.json";
  out["mesher_info"] = o.workdir + "/mesh_info.json";
  return out;
}

json run_any(const json& doc, const SolveOptions& o) {
  auto d = spec::parse_design(doc);
  if (d.symmetry != "3d" && d.symmetry != "xsec" && !d.mesh.file.empty()) {  // 2D full wave, imported mesh
    Fw2DModel m(std::move(d));
    m.run(o);
    return m.results();
  }
  if (d.symmetry == "3d") {
    Model3D m(std::move(d));
    m.run(o);
    return m.results();
  }
  AxiModel m(std::move(d));
  m.run(o);
  return m.results();
}

}  // namespace axmp
