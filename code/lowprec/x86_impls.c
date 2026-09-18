/* 7.2・7.3 x86 の実装の一覧。比較用に第6.3節の f32 の AVX-512 版も並べる */
#include <stdio.h>
#include "bench_lowprec.h"

extern const struct lp_kernel lp_x86_vnni, lp_x86_dpbf16;
void matmul_avx512(size_t l, size_t m, size_t n, float c[restrict l][n],
                   const float a[restrict l][m], const float b[restrict m][n]);   /* 第6.3節 */

void lp_describe(void) {}

LP_IMPLS(
    { "f32_avx512_14x32",   LP_KIND_F32,  NULL, matmul_avx512 },
    { "i8_vnni_14x32",      LP_KIND_I8,   &lp_x86_vnni, NULL },
    { "bf16_dpbf16_14x32",  LP_KIND_BF16, &lp_x86_dpbf16, NULL },
);
