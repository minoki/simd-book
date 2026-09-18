/* neon.c のマイクロカーネルを、カーネル単体の計測（neon_ukbench.c）から使うための表 */
#ifndef SIMDBOOK_NEON_KERNELS_H
#define SIMDBOOK_NEON_KERNELS_H

#include "framework.h"

struct neon_ukernel {
    const char *name;
    size_t mr, nr;
    ukernel_fn *fn;
};

extern const struct neon_ukernel neon_ukernels[];
extern const size_t neon_n_ukernels;

#endif
