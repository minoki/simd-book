/* 6.4 NEON マイクロカーネル */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <arm_neon.h>
#include "bench_matmul.h"
#include "framework.h"
#include "neon_kernels.h"

// ANCHOR: ukernel_8x8
/* mr = 8, nr = 8。アキュムレータは float32x4_t が 16 本 */
static void ukernel_8x8(size_t kc, const float *restrict ap,
                        const float *restrict bp,
                        float *restrict c, size_t ldc)
{
    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = c00, c10 = c00, c11 = c00,
                c20 = c00, c21 = c00, c30 = c00, c31 = c00,
                c40 = c00, c41 = c00, c50 = c00, c51 = c00,
                c60 = c00, c61 = c00, c70 = c00, c71 = c00;

    for (size_t p = 0; p < kc; p++) {
        float32x4_t b0 = vld1q_f32(bp), b1 = vld1q_f32(bp + 4);   /* B の 1 行 8 要素 */
        float32x4_t a0 = vld1q_f32(ap), a1 = vld1q_f32(ap + 4);   /* A の 1 列 8 要素 */
        /* i 行目：c[i][0:8] += a[i] * b[0:8]。a[i] はレーン指定で取り出す */
#define ROW(i, a, lane)                                  \
        c##i##0 = vfmaq_laneq_f32(c##i##0, b0, a, lane); \
        c##i##1 = vfmaq_laneq_f32(c##i##1, b1, a, lane)
        ROW(0, a0, 0); ROW(1, a0, 1); ROW(2, a0, 2); ROW(3, a0, 3);
        ROW(4, a1, 0); ROW(5, a1, 1); ROW(6, a1, 2); ROW(7, a1, 3);
#undef ROW
        ap += 8;
        bp += 8;
    }

    /* C のブロックに足し込む */
#define STORE(i)                                                       \
    vst1q_f32(c + i * ldc,     vaddq_f32(vld1q_f32(c + i * ldc),     c##i##0)); \
    vst1q_f32(c + i * ldc + 4, vaddq_f32(vld1q_f32(c + i * ldc + 4), c##i##1))
    STORE(0); STORE(1); STORE(2); STORE(3);
    STORE(4); STORE(5); STORE(6); STORE(7);
#undef STORE
}
// ANCHOR_END: ukernel_8x8

// ANCHOR: generic
/* アキュムレータの本数を変える実験用。MR と NR を定数で呼べば、
 * 内側の for がすべて展開され、acc[][] はレジスタに割り当てられる（はず） */
static inline float32x4_t fma_lane(float32x4_t acc, float32x4_t b,
                                   float32x4_t a, int lane)
{
    switch (lane) {     /* レーン番号は定数でなければならないので、定数に分岐する */
    case 0:  return vfmaq_laneq_f32(acc, b, a, 0);
    case 1:  return vfmaq_laneq_f32(acc, b, a, 1);
    case 2:  return vfmaq_laneq_f32(acc, b, a, 2);
    default: return vfmaq_laneq_f32(acc, b, a, 3);
    }
}

static inline __attribute__((always_inline))
void ukernel_generic(size_t kc, const float *restrict ap,
                     const float *restrict bp,
                     float *restrict c, size_t ldc,
                     const int MR, const int NR)
{
    float32x4_t acc[8][4];
    for (int i = 0; i < MR; i++)
        for (int j = 0; j < NR / 4; j++)
            acc[i][j] = vdupq_n_f32(0.0f);

    for (size_t p = 0; p < kc; p++) {
        float32x4_t a[2], b[4];
        for (int i = 0; i < (MR + 3) / 4; i++) a[i] = vld1q_f32(ap + 4 * i);
        for (int j = 0; j < NR / 4; j++)       b[j] = vld1q_f32(bp + 4 * j);
        for (int i = 0; i < MR; i++)
            for (int j = 0; j < NR / 4; j++)
                acc[i][j] = fma_lane(acc[i][j], b[j], a[i / 4], i % 4);
        ap += MR;
        bp += NR;
    }

    for (int i = 0; i < MR; i++)
        for (int j = 0; j < NR / 4; j++)
            vst1q_f32(c + i * ldc + 4 * j,
                      vaddq_f32(vld1q_f32(c + i * ldc + 4 * j), acc[i][j]));
}
// ANCHOR_END: generic

#define GENERIC(mr, nr)                                                     \
    static void ukernel_##mr##x##nr(size_t kc, const float *restrict ap,    \
                                    const float *restrict bp,               \
                                    float *restrict c, size_t ldc)          \
    { ukernel_generic(kc, ap, bp, c, ldc, mr, nr); }
GENERIC(1, 4)   /* アキュムレータ 1 本 */
GENERIC(2, 4)   /* 2 本 */
GENERIC(4, 4)   /* 4 本 */
GENERIC(8, 4)   /* 8 本 */
GENERIC(4, 12)  /* 12 本 */
GENERIC(8, 12)  /* 24 本（BLIS の Cortex-A 向けと同じ形） */
GENERIC(8, 16)  /* 32 本：レジスタが足りない */
#undef GENERIC

/* 8 × 8 を汎用版で書いたもの。手書き版と同じコードになるかの確認用 */
static void ukernel_8x8g(size_t kc, const float *restrict ap,
                         const float *restrict bp, float *restrict c, size_t ldc)
{
    ukernel_generic(kc, ap, bp, c, ldc, 8, 8);
}

// ANCHOR: prefetch
/* 8 × 8 に、C のブロックのプリフェッチを足したもの。
 * C を読むのはカーネルの最後なので、最初に先読みを出しておく */
static void ukernel_8x8_pf(size_t kc, const float *restrict ap,
                           const float *restrict bp,
                           float *restrict c, size_t ldc)
{
    for (size_t i = 0; i < 8; i++) {
        __builtin_prefetch(c + i * ldc, 1);   /* 1 = 書き込むつもりで */
    }
    ukernel_8x8(kc, ap, bp, c, ldc);
}
// ANCHOR_END: prefetch

const struct neon_ukernel neon_ukernels[] = {
    { "1x4",  1,  4, ukernel_1x4 },
    { "2x4",  2,  4, ukernel_2x4 },
    { "4x4",  4,  4, ukernel_4x4 },
    { "8x4",  8,  4, ukernel_8x4 },
    { "4x12", 4, 12, ukernel_4x12 },
    { "8x8",  8,  8, ukernel_8x8 },
    { "8x8g", 8,  8, ukernel_8x8g },
    { "8x12", 8, 12, ukernel_8x12 },
    { "8x16", 8, 16, ukernel_8x16 },
};
const size_t neon_n_ukernels = sizeof neon_ukernels / sizeof neon_ukernels[0];

// ANCHOR: matmul_neon
static const struct ukernel uk_8x8 = { .mr = 8, .nr = 8, .fn = ukernel_8x8 };

void matmul_neon(size_t l, size_t m, size_t n,
                 float c[restrict l][n],
                 const float a[restrict l][m],
                 const float b[restrict m][n])
{
    matmul_blis(&uk_8x8, l, m, n, c, a, b);
}
// ANCHOR_END: matmul_neon

static const struct ukernel uk_8x8_pf = { .mr = 8, .nr = 8, .fn = ukernel_8x8_pf };
static const struct ukernel uk_8x12 = { .mr = 8, .nr = 12, .fn = ukernel_8x12 };

static void matmul_neon_pf(size_t l, size_t m, size_t n, float c[restrict l][n],
                           const float a[restrict l][m], const float b[restrict m][n])
{
    matmul_blis(&uk_8x8_pf, l, m, n, c, a, b);
}

static void matmul_neon_8x12(size_t l, size_t m, size_t n, float c[restrict l][n],
                             const float a[restrict l][m], const float b[restrict m][n])
{
    matmul_blis(&uk_8x12, l, m, n, c, a, b);
}

// ANCHOR: nopack
/* パッキングなし。A と B を元の行列から直接読む 8 × 8 カーネル。
 * A の 8 要素は行をまたいで散らばっているので、1 要素ずつ読む */
static void ukernel_8x8_nopack(size_t kc, const float *a, size_t lda,
                               const float *b, size_t ldb,
                               float *c, size_t ldc)
{
    float32x4_t acc[8][2];
    for (int i = 0; i < 8; i++)
        acc[i][0] = acc[i][1] = vdupq_n_f32(0.0f);
    for (size_t p = 0; p < kc; p++) {
        float32x4_t b0 = vld1q_f32(b + p * ldb), b1 = vld1q_f32(b + p * ldb + 4);
        for (int i = 0; i < 8; i++) {
            float ai = a[i * lda + p];
            acc[i][0] = vfmaq_n_f32(acc[i][0], b0, ai);
            acc[i][1] = vfmaq_n_f32(acc[i][1], b1, ai);
        }
    }
    for (int i = 0; i < 8; i++) {
        vst1q_f32(c + i * ldc,     vaddq_f32(vld1q_f32(c + i * ldc),     acc[i][0]));
        vst1q_f32(c + i * ldc + 4, vaddq_f32(vld1q_f32(c + i * ldc + 4), acc[i][1]));
    }
}
// ANCHOR_END: nopack

static size_t min_size(size_t x, size_t y) { return x < y ? x : y; }

/* ブロッキングはそのままに、パッキングだけをやめたもの。
 * 8 の倍数に満たない端は ikj 順のスカラーで片付ける */
static void matmul_neon_nopack(size_t l, size_t m, size_t n,
                               float c[restrict l][n],
                               const float a[restrict l][m],
                               const float b[restrict m][n])
{
    const size_t mc = (matmul_blocking.mc + 7) / 8 * 8, kc = matmul_blocking.kc,
                 nc = (matmul_blocking.nc + 7) / 8 * 8;
    const size_t l8 = l / 8 * 8, n8 = n / 8 * 8;
    memset(c, 0, l * n * sizeof(float));
    for (size_t jc = 0; jc < n8; jc += nc) {
        size_t je = min_size(jc + nc, n8);
        for (size_t pc = 0; pc < m; pc += kc) {
            size_t kc_ = min_size(kc, m - pc);
            for (size_t ic = 0; ic < l8; ic += mc) {
                size_t ie = min_size(ic + mc, l8);
                for (size_t j = jc; j < je; j += 8)
                    for (size_t i = ic; i < ie; i += 8)
                        ukernel_8x8_nopack(kc_, &a[i][pc], m, &b[pc][j], n, &c[i][j], n);
            }
        }
    }
    for (size_t i = 0; i < l; i++) {
        size_t j0 = i < l8 ? n8 : 0;
        for (size_t k = 0; k < m; k++)
            for (size_t j = j0; j < n; j++)
                c[i][j] += a[i][k] * b[k][j];
    }
}

void matmul_describe(void)
{
#ifdef _OPENMP
    const char *t = getenv("OMP_NUM_THREADS");
    printf("# OpenMP: OMP_NUM_THREADS=%s\n", t ? t : "(unset)");
#endif
}

MATMUL_IMPLS(
    { "neon_8x8", matmul_neon },
    { "neon_8x8_pf", matmul_neon_pf },
    { "neon_8x12", matmul_neon_8x12 },
    { "neon_nopack", matmul_neon_nopack },
);
