#define VEGAM_BLP_ISA_NS default_isa
#define VEGAM_BLP_LANES 4
#define VEGAM_BLP_MAKE_OPS makeDefaultKernelOps
#include "solver/banded_lp_kernels_impl.hpp"

#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
#endif

namespace vegam {
namespace solver {
namespace detail {

namespace {

#if (defined(__x86_64__) || defined(_M_X64)) && \
    (defined(VEGAM_HAS_X86_AVX2) || defined(VEGAM_HAS_X86_AVX512))
inline std::uint64_t readXcr0() {
#if defined(_MSC_VER)
  return static_cast<std::uint64_t>(_xgetbv(0));
#elif defined(__GNUC__) || defined(__clang__)
  std::uint32_t eax = 0, edx = 0;
  __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
  return (static_cast<std::uint64_t>(edx) << 32) | eax;
#else
  return 0;
#endif
}

inline void queryCpuid(unsigned int leaf, unsigned int subleaf, unsigned int regs[4]) {
#if defined(_MSC_VER)
  int out[4]{};
  __cpuidex(out, static_cast<int>(leaf), static_cast<int>(subleaf));
  for (int i = 0; i < 4; ++i) regs[i] = static_cast<unsigned int>(out[i]);
#elif defined(__GNUC__) || defined(__clang__)
  __get_cpuid_count(leaf, subleaf, &regs[0], &regs[1], &regs[2], &regs[3]);
#else
  regs[0] = regs[1] = regs[2] = regs[3] = 0;
#endif
}
#endif

}  // namespace

KernelIsa detectKernelIsa() {
#if (defined(__x86_64__) || defined(_M_X64)) && \
    (defined(VEGAM_HAS_X86_AVX2) || defined(VEGAM_HAS_X86_AVX512))
  unsigned int leaf0[4]{};
  queryCpuid(0, 0, leaf0);
  if (leaf0[0] >= 7) {
    unsigned int leaf1[4]{};
    unsigned int leaf7[4]{};
    queryCpuid(1, 0, leaf1);
    queryCpuid(7, 0, leaf7);
    const bool hasOsxsave = (leaf1[2] & (1u << 27)) != 0;
    const bool hasAvx = (leaf1[2] & (1u << 28)) != 0;
    const bool hasFma = (leaf1[2] & (1u << 12)) != 0;
    if (hasOsxsave && hasAvx && hasFma) {
      const std::uint64_t xcr0 = readXcr0();
      const bool hasAvxState = (xcr0 & 0x6u) == 0x6u;
      const bool hasAvx2 = hasAvxState && ((leaf7[1] & (1u << 5)) != 0);
#ifdef VEGAM_HAS_X86_AVX512
      const bool hasAvx512State = (xcr0 & 0xE6u) == 0xE6u;
      const bool hasAvx512F = (leaf7[1] & (1u << 16)) != 0;
      const bool hasAvx512Dq = (leaf7[1] & (1u << 17)) != 0;
      const bool hasAvx512Vl = (leaf7[1] & (1u << 31)) != 0;
      if (hasAvx2 && hasAvx512State && hasAvx512F && hasAvx512Dq && hasAvx512Vl) {
        return KernelIsa::Avx512;
      }
#endif
#ifdef VEGAM_HAS_X86_AVX2
      if (hasAvx2) return KernelIsa::Avx2;
#endif
    }
  }
#endif
  return KernelIsa::Default;
}

bool kernelIsaCompiled(KernelIsa isa) {
  switch (isa) {
    case KernelIsa::Default:
      return true;
    case KernelIsa::Avx2:
#ifdef VEGAM_HAS_X86_AVX2
      return true;
#else
      return false;
#endif
    case KernelIsa::Avx512:
#ifdef VEGAM_HAS_X86_AVX512
      return true;
#else
      return false;
#endif
  }
  return false;
}

const BandedLPKernelOps& kernelOpsFor(KernelIsa isa) {
  static const KernelIsa kDetected = detectKernelIsa();
  if (isa == KernelIsa::Avx512 && kDetected != KernelIsa::Avx512) isa = kDetected;
  if (isa == KernelIsa::Avx2 && kDetected == KernelIsa::Default) isa = KernelIsa::Default;
  switch (isa) {
    case KernelIsa::Avx512:
#ifdef VEGAM_HAS_X86_AVX512
    {
      static const BandedLPKernelOps kAvx512Ops = makeAvx512KernelOps();
      return kAvx512Ops;
    }
#elif defined(VEGAM_HAS_X86_AVX2)
      return kernelOpsFor(KernelIsa::Avx2);
#else
      return kernelOpsFor(KernelIsa::Default);
#endif
    case KernelIsa::Avx2:
#ifdef VEGAM_HAS_X86_AVX2
    {
      static const BandedLPKernelOps kAvx2Ops = makeAvx2KernelOps();
      return kAvx2Ops;
    }
#else
      return kernelOpsFor(KernelIsa::Default);
#endif
    case KernelIsa::Default:
    default: {
      static const BandedLPKernelOps kDefaultOps = makeDefaultKernelOps();
      return kDefaultOps;
    }
  }
}

const BandedLPKernelOps& activeKernelOps() {
  static const BandedLPKernelOps& kOps = kernelOpsFor(detectKernelIsa());
  return kOps;
}

}  // namespace detail
}  // namespace solver
}  // namespace vegam
