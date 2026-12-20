#ifndef VEGAM_SOLVER_BANDED_LP_KERNELS_HPP
#define VEGAM_SOLVER_BANDED_LP_KERNELS_HPP

#include <array>
#include <cstddef>

#if defined(__GNUC__) || defined(__clang__)
#define VEGAM_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define VEGAM_RESTRICT __restrict
#else
#define VEGAM_RESTRICT
#endif

namespace vegam {
namespace solver {
namespace detail {

// Strictly Eigen-free POD types and raw-pointer function table so AVX2/AVX-512
// translation units never see Eigen headers (whose alignment macros change with
// -mavx2 / -mavx512f and would otherwise break ABI across TUs).
constexpr int kKernelWidth = 4;
constexpr int kKernelCostWidth = 6;

struct AbsCost {
  std::ptrdiff_t start;
  std::array<double, kKernelCostWidth> coef;
  double target;
  double weight;
  int width;
};

enum class KernelIsa { Default, Avx2, Avx512 };

struct BandedLPKernelOps {
  void (*preparePredictor)(std::ptrdiff_t m, const double* VEGAM_RESTRICT Axd,
                           const double* VEGAM_RESTRICT sd, const double* VEGAM_RESTRICT yd,
                           const double* VEGAM_RESTRICT bd, double* VEGAM_RESTRICT rpd,
                           double* VEGAM_RESTRICT Dd, double* VEGAM_RESTRICT tmpd, double& gap,
                           double& rp);

  void (*affineStep)(std::ptrdiff_t m, const double* VEGAM_RESTRICT Adxd,
                     const double* VEGAM_RESTRICT rpd, const double* VEGAM_RESTRICT sd,
                     const double* VEGAM_RESTRICT yd, double* VEGAM_RESTRICT dyd,
                     double* VEGAM_RESTRICT dsd, double& ap_aff, double& ad_aff, double& S1,
                     double& S2, double& S3);

  void (*correctorStep)(std::ptrdiff_t m, const double* VEGAM_RESTRICT Adxd,
                        const double* VEGAM_RESTRICT rpd, const double* VEGAM_RESTRICT Dd,
                        const double* VEGAM_RESTRICT sd, const double* VEGAM_RESTRICT yd,
                        const double* VEGAM_RESTRICT zd, double* VEGAM_RESTRICT dyd,
                        double* VEGAM_RESTRICT dsd, double& ap, double& ad);

  double (*centralityTarget)(std::ptrdiff_t m, const double* VEGAM_RESTRICT sd,
                             const double* VEGAM_RESTRICT yd, const double* VEGAM_RESTRICT dsd,
                             const double* VEGAM_RESTRICT dyd, double* VEGAM_RESTRICT tmpd,
                             double ap_t, double ad_t, double lo_t, double hi_t);

  void (*centralityStep)(std::ptrdiff_t m, const double* VEGAM_RESTRICT Addxd,
                         const double* VEGAM_RESTRICT sd, const double* VEGAM_RESTRICT yd,
                         const double* VEGAM_RESTRICT dsd, const double* VEGAM_RESTRICT dyd,
                         const double* VEGAM_RESTRICT Dd, const double* VEGAM_RESTRICT tmpd,
                         double& ap_try, double& ad_try);

  void (*multiply)(std::ptrdiff_t nn, std::ptrdiff_t m, std::ptrdiff_t K, std::ptrdiff_t n,
                   bool hasBounds, std::ptrdiff_t groups, const std::ptrdiff_t* groupBegin,
                   const double* a0, const double* a1, const double* a2, const double* a3,
                   const AbsCost* absCosts, const double* xd, double* o);

  void (*multiplyTransposed)(std::ptrdiff_t nn, std::ptrdiff_t m, std::ptrdiff_t K,
                             std::ptrdiff_t n, bool hasBounds, std::ptrdiff_t groups,
                             const std::ptrdiff_t* groupBegin, const double* a0, const double* a1,
                             const double* a2, const double* a3, const AbsCost* absCosts,
                             const double* yd, double* o);

  bool (*factorNormal4)(std::ptrdiff_t nn, std::ptrdiff_t m, std::ptrdiff_t K, std::ptrdiff_t n,
                        bool hasBounds, std::ptrdiff_t groups, const std::ptrdiff_t* groupBegin,
                        const double* a0, const double* a1, const double* a2, const double* a3,
                        const AbsCost* absCosts, const double* dd, const double* tmpd, double* Ld,
                        double* invD, double* Ud, double* absInvDiag, double* absOff,
                        double* absRatio, double* rhss);

  bool (*factorNormal6)(std::ptrdiff_t nn, std::ptrdiff_t m, std::ptrdiff_t K, std::ptrdiff_t n,
                        bool hasBounds, std::ptrdiff_t groups, const std::ptrdiff_t* groupBegin,
                        const double* a0, const double* a1, const double* a2, const double* a3,
                        const AbsCost* absCosts, const double* dd, const double* tmpd, double* Ld,
                        double* invD, double* Ud, double* absInvDiag, double* absOff,
                        double* absRatio, double* rhss);

  void (*solveNormal4)(std::ptrdiff_t nn, std::ptrdiff_t K, const AbsCost* absCosts,
                       const double* absInvDiag, const double* absOff, const double* absRatio,
                       const double* L, const double* U, const double* invD, double* r);

  void (*solveNormal6)(std::ptrdiff_t nn, std::ptrdiff_t K, const AbsCost* absCosts,
                       const double* absInvDiag, const double* absOff, const double* absRatio,
                       const double* L, const double* U, const double* invD, double* r);

  void (*fusedCorrectorRhs)(std::ptrdiff_t nn, std::ptrdiff_t m, std::ptrdiff_t K, std::ptrdiff_t n,
                            bool hasBounds, std::ptrdiff_t groups, const std::ptrdiff_t* groupBegin,
                            const double* a0, const double* a1, const double* a2, const double* a3,
                            const AbsCost* absCosts, const double* dsd, const double* dyd,
                            const double* sd, const double* yd, const double* tmpd, double* zd,
                            double* o, double smu);

  void (*updateStep)(std::ptrdiff_t m, const double* VEGAM_RESTRICT Adxd,
                     const double* VEGAM_RESTRICT dsd, const double* VEGAM_RESTRICT dyd, double ap,
                     double ad, double* VEGAM_RESTRICT Axd, double* VEGAM_RESTRICT sd,
                     double* VEGAM_RESTRICT yd);
};

BandedLPKernelOps makeDefaultKernelOps();
#ifdef VEGAM_HAS_X86_AVX2
BandedLPKernelOps makeAvx2KernelOps();
#endif
#ifdef VEGAM_HAS_X86_AVX512
BandedLPKernelOps makeAvx512KernelOps();
#endif

KernelIsa detectKernelIsa();
bool kernelIsaCompiled(KernelIsa isa);
const BandedLPKernelOps& kernelOpsFor(KernelIsa isa);
const BandedLPKernelOps& activeKernelOps();

}  // namespace detail
}  // namespace solver
}  // namespace vegam

#endif
