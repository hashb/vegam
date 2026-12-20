#define VEGAM_BLP_ISA_NS avx512
#define VEGAM_BLP_LANES 8
#define VEGAM_BLP_MAKE_OPS makeAvx512KernelOps
#include "solver/banded_lp_kernels_impl.hpp"
