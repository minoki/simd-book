/* 6.6 RVV マイクロカーネル。-march=rv64gcv でビルドし、
 * qemu-riscv64 -cpu rv64,v=true,vlen=256 / vlen=512 の両方で検証する */
#include <stdio.h>
#include <riscv_vector.h>
#include "bench_matmul.h"
#include "framework.h"

// ANCHOR: ukernel_m1
/* LMUL = 1。mr = 8, nr = 2 * VLMAX。アキュムレータは 16 本 */
static void ukernel_rvv_m1(size_t kc, const float *restrict ap,
                           const float *restrict bp,
                           float *restrict c, size_t ldc)
{
    const size_t vl = __riscv_vsetvlmax_e32m1();    /* ループの外で 1 回だけ */
    vfloat32m1_t c00 = __riscv_vfmv_v_f_f32m1(0.0f, vl), c01 = c00, c10 = c00, c11 = c00,
                 c20 = c00, c21 = c00, c30 = c00, c31 = c00,
                 c40 = c00, c41 = c00, c50 = c00, c51 = c00,
                 c60 = c00, c61 = c00, c70 = c00, c71 = c00;

    for (size_t p = 0; p < kc; p++) {
        vfloat32m1_t b0 = __riscv_vle32_v_f32m1(bp, vl);
        vfloat32m1_t b1 = __riscv_vle32_v_f32m1(bp + vl, vl);
        /* A の要素はスカラーのまま渡す。ブロードキャストは要らない */
#define ROW(i)                                                   \
        c##i##0 = __riscv_vfmacc_vf_f32m1(c##i##0, ap[i], b0, vl); \
        c##i##1 = __riscv_vfmacc_vf_f32m1(c##i##1, ap[i], b1, vl)
        ROW(0); ROW(1); ROW(2); ROW(3); ROW(4); ROW(5); ROW(6); ROW(7);
#undef ROW
        ap += 8;
        bp += 2 * vl;
    }

#define STORE(i)                                                              \
    __riscv_vse32_v_f32m1(c + i * ldc, __riscv_vfadd_vv_f32m1(                \
        __riscv_vle32_v_f32m1(c + i * ldc, vl), c##i##0, vl), vl);            \
    __riscv_vse32_v_f32m1(c + i * ldc + vl, __riscv_vfadd_vv_f32m1(           \
        __riscv_vle32_v_f32m1(c + i * ldc + vl, vl), c##i##1, vl), vl)
    STORE(0); STORE(1); STORE(2); STORE(3); STORE(4); STORE(5); STORE(6); STORE(7);
#undef STORE
}
// ANCHOR_END: ukernel_m1

// ANCHOR: ukernel_m4
/* LMUL = 4。レジスタは 8 組しかないので mr = 6 に抑え、nr = VLMAX（m4）とする */
static void ukernel_rvv_m4(size_t kc, const float *restrict ap,
                           const float *restrict bp,
                           float *restrict c, size_t ldc)
{
    const size_t vl = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t c0 = __riscv_vfmv_v_f_f32m4(0.0f, vl), c1 = c0, c2 = c0,
                 c3 = c0, c4 = c0, c5 = c0;

    for (size_t p = 0; p < kc; p++) {
        vfloat32m4_t b = __riscv_vle32_v_f32m4(bp, vl);
#define ROW(i) c##i = __riscv_vfmacc_vf_f32m4(c##i, ap[i], b, vl)
        ROW(0); ROW(1); ROW(2); ROW(3); ROW(4); ROW(5);
#undef ROW
        ap += 6;
        bp += vl;
    }

#define STORE(i)                                                   \
    __riscv_vse32_v_f32m4(c + i * ldc, __riscv_vfadd_vv_f32m4(     \
        __riscv_vle32_v_f32m4(c + i * ldc, vl), c##i, vl), vl)
    STORE(0); STORE(1); STORE(2); STORE(3); STORE(4); STORE(5);
#undef STORE
}
// ANCHOR_END: ukernel_m4

static void matmul_rvv_m1(size_t l, size_t m, size_t n,
                          float c[restrict l][n],
                          const float a[restrict l][m],
                          const float b[restrict m][n])
{
    const struct ukernel uk = { .mr = 8, .nr = 2 * __riscv_vsetvlmax_e32m1(),
                                .fn = ukernel_rvv_m1 };
    matmul_blis(&uk, l, m, n, c, a, b);
}

static void matmul_rvv_m4(size_t l, size_t m, size_t n,
                          float c[restrict l][n],
                          const float a[restrict l][m],
                          const float b[restrict m][n])
{
    const struct ukernel uk = { .mr = 6, .nr = __riscv_vsetvlmax_e32m4(),
                                .fn = ukernel_rvv_m4 };
    matmul_blis(&uk, l, m, n, c, a, b);
}

void matmul_describe(void)
{
    /* 意図したコアで走っていることを毎回確かめる（付録 A.3） */
    printf("# RVV: VLMAX (e32, m1) = %zu, (e32, m4) = %zu\n",
           __riscv_vsetvlmax_e32m1(), __riscv_vsetvlmax_e32m4());
}

MATMUL_IMPLS(
    { "rvv_m1_8x2v", matmul_rvv_m1 },
    { "rvv_m4_6x4v", matmul_rvv_m4 },
);
