#define VEGAM_BLP_ISA_NS avx2
#define VEGAM_BLP_LANES 4
#define VEGAM_BLP_MAKE_OPS makeAvx2KernelOps
#include "solver/banded_lp_kernels_impl.hpp"
