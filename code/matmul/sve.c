/* 6.5 SVE マイクロカーネル。-march=armv8.2-a+sve でビルドし、
 * qemu-aarch64 -cpu max,sve256=on / sve512=on の両方で検証する */
#include <stdio.h>
#include <arm_sve.h>
#include "bench_matmul.h"
#include "framework.h"

// ANCHOR: ukernel
/* mr = 8, nr = 2 * VL。VL（f32 のレーン数）は実行時まで分からない。
 * svfloat32_t は配列に置けないので、アキュムレータ 16 本を個別の変数にする */
static void ukernel_sve_8x2v(size_t kc, const float *restrict ap,
                             const float *restrict bp,
                             float *restrict c, size_t ldc)
{
    const svbool_t pg = svptrue_b32();
    const size_t vl = svcntw();
    svfloat32_t c00 = svdup_f32(0.0f), c01 = c00, c10 = c00, c11 = c00,
                c20 = c00, c21 = c00, c30 = c00, c31 = c00,
                c40 = c00, c41 = c00, c50 = c00, c51 = c00,
                c60 = c00, c61 = c00, c70 = c00, c71 = c00;

    for (size_t p = 0; p < kc; p++) {
        svfloat32_t b0 = svld1_f32(pg, bp), b1 = svld1_f32(pg, bp + vl);
        /* A の 8 要素を 4 要素ずつ読み、128bit のセグメントごとに複製する */
        svfloat32_t a0 = svld1rq_f32(pg, ap), a1 = svld1rq_f32(pg, ap + 4);
#define ROW(i, a, lane)                                  \
        c##i##0 = svmla_lane_f32(c##i##0, b0, a, lane);  \
        c##i##1 = svmla_lane_f32(c##i##1, b1, a, lane)
        ROW(0, a0, 0); ROW(1, a0, 1); ROW(2, a0, 2); ROW(3, a0, 3);
        ROW(4, a1, 0); ROW(5, a1, 1); ROW(6, a1, 2); ROW(7, a1, 3);
#undef ROW
        ap += 8;
        bp += 2 * vl;
    }

#define STORE(i)                                                                     \
    svst1_f32(pg, c + i * ldc,      svadd_f32_x(pg, svld1_f32(pg, c + i * ldc),      c##i##0)); \
    svst1_f32(pg, c + i * ldc + vl, svadd_f32_x(pg, svld1_f32(pg, c + i * ldc + vl), c##i##1))
    STORE(0); STORE(1); STORE(2); STORE(3); STORE(4); STORE(5); STORE(6); STORE(7);
#undef STORE
}
// ANCHOR_END: ukernel

// ANCHOR: matmul
static void matmul_sve(size_t l, size_t m, size_t n,
                       float c[restrict l][n],
                       const float a[restrict l][m],
                       const float b[restrict m][n])
{
    /* nr がベクトル長で決まるので、カーネルの記述は実行時に作る */
    const struct ukernel uk = { .mr = 8, .nr = 2 * svcntw(), .fn = ukernel_sve_8x2v };
    matmul_blis(&uk, l, m, n, c, a, b);
}
// ANCHOR_END: matmul

void matmul_describe(void)
{
    printf("# SVE: VL = %zu bits, nr = %zu\n", svcntb() * 8, 2 * svcntw());
}

MATMUL_IMPLS({ "sve_8x2v", matmul_sve });
