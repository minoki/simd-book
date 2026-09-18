/* 7.4 BFDOT / BFMMLA（FEAT_BF16）の bf16 マイクロカーネル。clang でビルドする */
#include <arm_neon.h>
#include "lowprec.h"

// ANCHOR: bfdot
/* BFDOT：mr = 8, nr = 12, G = 2。k の 2 個組ごとに、
 * A は 8 行 × 2 個（ベクトル 2 本）、B は 12 列 × 2 個（3 本） */
static void ukernel_bfdot_8x12(size_t kp, const void *restrict ap_,
                               const void *restrict bp_, void *restrict c_, size_t ldc)
{
    const bfloat16_t *ap = ap_, *bp = bp_;
    float *c = c_;
    float32x4_t acc[8][3];
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 3; j++)
            acc[i][j] = vdupq_n_f32(0.0f);

    for (size_t k = 0; k < kp; k += 2) {
        bfloat16x8_t a0 = vld1q_bf16(ap), a1 = vld1q_bf16(ap + 8);
        bfloat16x8_t b0 = vld1q_bf16(bp), b1 = vld1q_bf16(bp + 8), b2 = vld1q_bf16(bp + 16);
#define ROW(i, a, lane)                                          \
        acc[i][0] = vbfdotq_laneq_f32(acc[i][0], b0, a, lane);   \
        acc[i][1] = vbfdotq_laneq_f32(acc[i][1], b1, a, lane);   \
        acc[i][2] = vbfdotq_laneq_f32(acc[i][2], b2, a, lane)
        ROW(0, a0, 0); ROW(1, a0, 1); ROW(2, a0, 2); ROW(3, a0, 3);
        ROW(4, a1, 0); ROW(5, a1, 1); ROW(6, a1, 2); ROW(7, a1, 3);
#undef ROW
        ap += 16;
        bp += 24;
    }

    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 3; j++)
            vst1q_f32(c + i * ldc + 4 * j, acc[i][j]);
}
// ANCHOR_END: bfdot

// ANCHOR: bfmmla
/* BFMMLA：mr = 8, nr = 8, G = 4。k の 4 個組ごとに、
 * A は 8 行 × 4 個（2 行ずつベクトル 4 本）、B も 8 列 × 4 個（2 列ずつ 4 本）。
 * アキュムレータの並びは SMMLA と同じく C の 2 × 2 の小行列 */
static void ukernel_bfmmla_8x8(size_t kp, const void *restrict ap_,
                               const void *restrict bp_, void *restrict c_, size_t ldc)
{
    const bfloat16_t *ap = ap_, *bp = bp_;
    float *c = c_;
    float32x4_t acc[4][4];
    for (int p = 0; p < 4; p++)
        for (int q = 0; q < 4; q++)
            acc[p][q] = vdupq_n_f32(0.0f);

    for (size_t k = 0; k < kp; k += 4) {
        bfloat16x8_t a[4], b[4];
        for (int p = 0; p < 4; p++) a[p] = vld1q_bf16(ap + 8 * p);
        for (int q = 0; q < 4; q++) b[q] = vld1q_bf16(bp + 8 * q);
        for (int p = 0; p < 4; p++)
            for (int q = 0; q < 4; q++)
                acc[p][q] = vbfmmlaq_f32(acc[p][q], a[p], b[q]);   /* 2×4 と 4×2 の積 */
        ap += 32;
        bp += 32;
    }

    for (int p = 0; p < 4; p++)
        for (int q = 0; q < 4; q++) {
            vst1_f32(c + (2 * p) * ldc + 2 * q,     vget_low_f32(acc[p][q]));
            vst1_f32(c + (2 * p + 1) * ldc + 2 * q, vget_high_f32(acc[p][q]));
        }
}
// ANCHOR_END: bfmmla

const struct lp_kernel lp_neon_bfdot = {
    .mr = 8, .nr = 12, .g = 2, .type_a = LP_BF16, .type_b = LP_BF16, .fn = ukernel_bfdot_8x12,
};
const struct lp_kernel lp_neon_bfmmla = {
    .mr = 8, .nr = 8, .g = 4, .type_a = LP_BF16, .type_b = LP_BF16, .fn = ukernel_bfmmla_8x8,
};
