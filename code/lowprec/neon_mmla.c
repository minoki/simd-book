/* 7.4 SMMLA（FEAT_I8MM）の int8 マイクロカーネル。clang でビルドする */
#include <arm_neon.h>
#include "lowprec.h"

// ANCHOR: ukernel
/* mr = 8, nr = 8, G = 8。k の 8 個組ごとに、
 * A は 8 行 × 8 個 = 64 バイト（2 行ずつベクトル 4 本）、B も 8 列 × 8 個 = 64 バイト（2 列ずつ 4 本）。
 * アキュムレータ acc[p][q] は C の 2 × 2 の小行列
 *   { c[2p][2q], c[2p][2q+1], c[2p+1][2q], c[2p+1][2q+1] } を持つ */
static void ukernel_smmla_8x8(size_t kp, const void *restrict ap_,
                              const void *restrict bp_, void *restrict c_, size_t ldc)
{
    const int8_t *ap = ap_, *bp = bp_;
    int32_t *c = c_;
    int32x4_t acc[4][4];
    for (int p = 0; p < 4; p++)
        for (int q = 0; q < 4; q++)
            acc[p][q] = vdupq_n_s32(0);

    for (size_t k = 0; k < kp; k += 8) {
        int8x16_t a[4], b[4];
        for (int p = 0; p < 4; p++) a[p] = vld1q_s8(ap + 16 * p);   /* 行 2p と 2p+1 */
        for (int q = 0; q < 4; q++) b[q] = vld1q_s8(bp + 16 * q);   /* 列 2q と 2q+1 */
        for (int p = 0; p < 4; p++)
            for (int q = 0; q < 4; q++)
                acc[p][q] = vmmlaq_s32(acc[p][q], a[p], b[q]);      /* 2×8 と 8×2 の積 */
        ap += 64;
        bp += 64;
    }

    for (int p = 0; p < 4; p++)
        for (int q = 0; q < 4; q++) {
            vst1_s32(c + (2 * p) * ldc + 2 * q,     vget_low_s32(acc[p][q]));
            vst1_s32(c + (2 * p + 1) * ldc + 2 * q, vget_high_s32(acc[p][q]));
        }
}
// ANCHOR_END: ukernel

/* 8 × 12 版。アキュムレータ 24 本。B は 1 本ずつ読んで使い捨てる */
static void ukernel_smmla_8x12(size_t kp, const void *restrict ap_,
                               const void *restrict bp_, void *restrict c_, size_t ldc)
{
    const int8_t *ap = ap_, *bp = bp_;
    int32_t *c = c_;
    int32x4_t acc[4][6];
    for (int p = 0; p < 4; p++)
        for (int q = 0; q < 6; q++)
            acc[p][q] = vdupq_n_s32(0);

    for (size_t k = 0; k < kp; k += 8) {
        int8x16_t a[4];
        for (int p = 0; p < 4; p++) a[p] = vld1q_s8(ap + 16 * p);
        for (int q = 0; q < 6; q++) {
            int8x16_t b = vld1q_s8(bp + 16 * q);
            for (int p = 0; p < 4; p++)
                acc[p][q] = vmmlaq_s32(acc[p][q], a[p], b);
        }
        ap += 64;
        bp += 96;
    }

    for (int p = 0; p < 4; p++)
        for (int q = 0; q < 6; q++) {
            vst1_s32(c + (2 * p) * ldc + 2 * q,     vget_low_s32(acc[p][q]));
            vst1_s32(c + (2 * p + 1) * ldc + 2 * q, vget_high_s32(acc[p][q]));
        }
}

const struct lp_kernel lp_neon_smmla = {
    .mr = 8, .nr = 8, .g = 8, .type_a = LP_I8, .type_b = LP_I8, .fn = ukernel_smmla_8x8,
};
const struct lp_kernel lp_neon_smmla_8x12 = {
    .mr = 8, .nr = 12, .g = 8, .type_a = LP_I8, .type_b = LP_I8, .fn = ukernel_smmla_8x12,
};
