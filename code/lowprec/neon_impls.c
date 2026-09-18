/* 7.4 Arm の実装の一覧。比較用に第6章の f32 の NEON 版も並べる */
#include <stdio.h>
#include "bench_lowprec.h"

extern const struct lp_kernel lp_neon_sdot, lp_neon_smmla, lp_neon_smmla_8x12,
                              lp_neon_bfdot, lp_neon_bfmmla;
void matmul_neon(size_t l, size_t m, size_t n, float c[restrict l][n],
                 const float a[restrict l][m], const float b[restrict m][n]);   /* 第6.4節 */

void lp_describe(void) {}

LP_IMPLS(
    { "f32_fmla_8x8",   LP_KIND_F32,  NULL, matmul_neon },
    { "i8_sdot_8x12",   LP_KIND_I8,   &lp_neon_sdot, NULL },
    { "i8_smmla_8x8",   LP_KIND_I8,   &lp_neon_smmla, NULL },
    { "i8_smmla_8x12",  LP_KIND_I8,   &lp_neon_smmla_8x12, NULL },
    { "bf16_bfdot_8x12", LP_KIND_BF16, &lp_neon_bfdot, NULL },
    { "bf16_bfmmla_8x8", LP_KIND_BF16, &lp_neon_bfmmla, NULL },
);
