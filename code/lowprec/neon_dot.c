/* 7.4 SDOT（FEAT_DotProd）の int8 マイクロカーネル。
 * clang でビルドする（gcc はアキュムレータの配列をレジスタに置き切れない。第6.4.1節） */
#include <arm_neon.h>
#include "lowprec.h"

// ANCHOR: ukernel
/* mr = 8, nr = 12, G = 4。k の 4 個組ごとに、
 * A は 8 行 × 4 個 = 32 バイト（ベクトル 2 本）、B は 12 列 × 4 個 = 48 バイト（3 本） */
static void ukernel_sdot_8x12(size_t kp, const void *restrict ap_,
                              const void *restrict bp_, void *restrict c_, size_t ldc)
{
    const int8_t *ap = ap_, *bp = bp_;
    int32_t *c = c_;
    int32x4_t acc[8][3];
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 3; j++)
            acc[i][j] = vdupq_n_s32(0);

    for (size_t k = 0; k < kp; k += 4) {
        int8x16_t a0 = vld1q_s8(ap), a1 = vld1q_s8(ap + 16);
        int8x16_t b0 = vld1q_s8(bp), b1 = vld1q_s8(bp + 16), b2 = vld1q_s8(bp + 32);
        /* i 行目：c[i][4j:4j+4] += Σ_{4 個} b[.][4j:4j+4] * a[i][.]。
         * a[i] の 4 バイトはレーン指定で取り出す */
#define ROW(i, a, lane)                                        \
        acc[i][0] = vdotq_laneq_s32(acc[i][0], b0, a, lane);   \
        acc[i][1] = vdotq_laneq_s32(acc[i][1], b1, a, lane);   \
        acc[i][2] = vdotq_laneq_s32(acc[i][2], b2, a, lane)
        ROW(0, a0, 0); ROW(1, a0, 1); ROW(2, a0, 2); ROW(3, a0, 3);
        ROW(4, a1, 0); ROW(5, a1, 1); ROW(6, a1, 2); ROW(7, a1, 3);
#undef ROW
        ap += 32;
        bp += 48;
    }

    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 3; j++)
            vst1q_s32(c + i * ldc + 4 * j, acc[i][j]);
}
// ANCHOR_END: ukernel

const struct lp_kernel lp_neon_sdot = {
    .mr = 8, .nr = 12, .g = 4, .type_a = LP_I8, .type_b = LP_I8, .fn = ukernel_sdot_8x12,
};
