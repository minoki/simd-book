/* 7.5 SpacemiT IME（Xsmti8i32mm）の int8 マイクロカーネル。K3 の A100 コア（VLEN = 1024）専用。
 *
 * 手元のツールチェーン（binutils 2.42）は smt.vmadot のニーモニックを知らないので、
 * 命令のエンコーディング（仕様書の第8章）を数値で埋め込む。
 * -DIME_SIMULATE を付けると、命令の代わりに仕様書の疑似コードを C で書いたものを使う。
 * これはパッキングと結果の並べ替えのロジックを、実機なしで確かめるためのもの */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "bench_lowprec.h"
#ifndef IME_SIMULATE
#include <riscv_vector.h>
#endif

enum { TM = 8, TN = 8, TK = 16 };   /* A100 の int8 のタイル：8 × 16 と 16 × 8 から 8 × 8 */

#ifdef IME_SIMULATE
// ANCHOR: model
/* smt.vmadot vd, vs1, vs2 の意味（仕様書 5.1.3 の疑似コードを A100 の場合に書き下したもの）。
 * vs1 は A のタイル 8 行 × 16 個（行優先）、vs2 は B のタイル 8 列 × 16 個（列優先）、
 * vd と vd+1 の 2 本が C のタイル 8 × 8（行優先、int32） */
static void vmadot_model(int32_t vd[TM * TN], const int8_t vs1[TM * TK], const int8_t vs2[TN * TK])
{
    for (int p = 0; p < TM * TN; p++) {
        int i = (p / TM) * TK, j = (p % TN) * TK;
        for (int q = 0; q < TK; q++)
            vd[p] += vs1[i + q] * vs2[j + q];
    }
}
// ANCHOR_END: model
#endif

// ANCHOR: ukernel
/* mr = 16, nr = 32, G = 16。k の 16 個組ごとに、A のタイル 2 枚（v0, v1）と B のタイル 4 枚
 * （v2〜v5）を読み、2 × 4 = 8 枚の C のタイル（v8〜v23 の偶数番から 2 本ずつ）に足し込む */
#define SMT_VMADOT(vd, vs1, vs2)                                     \
    ((1u << 31) | (3u << 29) | (1u << 25) | ((unsigned)(vs2) << 20) | \
     ((unsigned)(vs1) << 15) | (3u << 12) | ((unsigned)(vd) << 7) | 0x2bu)

static void ukernel_ime_16x32(size_t kp, const void *restrict ap_,
                              const void *restrict bp_, void *restrict c_, size_t ldc)
{
    const int8_t *ap = ap_, *bp = bp_;
    int32_t *c = c_;
    int32_t tile[2][4][TM * TN];    /* C のタイル 8 枚。タイルの中は 8 × 8 の行優先 */
#ifdef IME_SIMULATE
    for (int p = 0; p < 2; p++)
        for (int q = 0; q < 4; q++)
            for (int t = 0; t < TM * TN; t++) tile[p][q][t] = 0;
    for (size_t k = 0; k < kp; k += TK, ap += 2 * TM * TK, bp += 4 * TN * TK)
        for (int p = 0; p < 2; p++)
            for (int q = 0; q < 4; q++)
                vmadot_model(tile[p][q], ap + p * TM * TK, bp + q * TN * TK);
#else
    int32_t *tp = &tile[0][0][0];
    __asm__ volatile(
        "vsetvli    t0, zero, e32, m2\n"
        "vmv.v.i    v8, 0\n  vmv.v.i v10, 0\n vmv.v.i v12, 0\n vmv.v.i v14, 0\n"
        "vmv.v.i    v16, 0\n vmv.v.i v18, 0\n vmv.v.i v20, 0\n vmv.v.i v22, 0\n"
        "vsetvli    t0, zero, e8, m1\n"          /* 1 本 = 128 バイト = タイル 1 枚 */
        "1:\n"
        "vle8.v     v0, (%[ap])\n  addi %[ap], %[ap], 128\n"
        "vle8.v     v1, (%[ap])\n  addi %[ap], %[ap], 128\n"
        "vle8.v     v2, (%[bp])\n  addi %[bp], %[bp], 128\n"
        "vle8.v     v3, (%[bp])\n  addi %[bp], %[bp], 128\n"
        "vle8.v     v4, (%[bp])\n  addi %[bp], %[bp], 128\n"
        "vle8.v     v5, (%[bp])\n  addi %[bp], %[bp], 128\n"
        ".insn 4, (%[m00]) & 0xffffffff\n"       /* smt.vmadot v8,  v0, v2 */
        ".insn 4, (%[m01]) & 0xffffffff\n"       /* smt.vmadot v10, v0, v3 */
        ".insn 4, (%[m02]) & 0xffffffff\n"       /* smt.vmadot v12, v0, v4 */
        ".insn 4, (%[m03]) & 0xffffffff\n"       /* smt.vmadot v14, v0, v5 */
        ".insn 4, (%[m10]) & 0xffffffff\n"       /* smt.vmadot v16, v1, v2 */
        ".insn 4, (%[m11]) & 0xffffffff\n"       /* smt.vmadot v18, v1, v3 */
        ".insn 4, (%[m12]) & 0xffffffff\n"       /* smt.vmadot v20, v1, v4 */
        ".insn 4, (%[m13]) & 0xffffffff\n"       /* smt.vmadot v22, v1, v5 */
        "addi       %[k], %[k], -16\n"
        "bnez       %[k], 1b\n"
        "vsetvli    t0, zero, e32, m2\n"         /* タイル 1 枚 = 2 本 = 256 バイト */
        "vse32.v    v8,  (%[t])\n  addi %[t], %[t], 256\n"
        "vse32.v    v10, (%[t])\n  addi %[t], %[t], 256\n"
        "vse32.v    v12, (%[t])\n  addi %[t], %[t], 256\n"
        "vse32.v    v14, (%[t])\n  addi %[t], %[t], 256\n"
        "vse32.v    v16, (%[t])\n  addi %[t], %[t], 256\n"
        "vse32.v    v18, (%[t])\n  addi %[t], %[t], 256\n"
        "vse32.v    v20, (%[t])\n  addi %[t], %[t], 256\n"
        "vse32.v    v22, (%[t])\n"
        : [ap] "+r"(ap), [bp] "+r"(bp), [k] "+r"(kp), [t] "+r"(tp)
        : [m00] "i"(SMT_VMADOT(8, 0, 2)),  [m01] "i"(SMT_VMADOT(10, 0, 3)),
          [m02] "i"(SMT_VMADOT(12, 0, 4)), [m03] "i"(SMT_VMADOT(14, 0, 5)),
          [m10] "i"(SMT_VMADOT(16, 1, 2)), [m11] "i"(SMT_VMADOT(18, 1, 3)),
          [m12] "i"(SMT_VMADOT(20, 1, 4)), [m13] "i"(SMT_VMADOT(22, 1, 5))
        : "t0", "memory", "v0", "v1", "v2", "v3", "v4", "v5",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
#endif
    /* タイルを C の 16 × 32 のブロックに並べ直す */
    for (int p = 0; p < 2; p++)
        for (int q = 0; q < 4; q++)
            for (int i = 0; i < TM; i++)
                for (int j = 0; j < TN; j++)
                    c[(TM * p + i) * ldc + TN * q + j] = tile[p][q][i * TN + j];
}
// ANCHOR_END: ukernel

static const struct lp_kernel lp_ime = {
    .mr = 16, .nr = 32, .g = TK, .type_a = LP_I8, .type_b = LP_I8, .fn = ukernel_ime_16x32,
};

void lp_describe(void)
{
#ifdef IME_SIMULATE
    printf("# IME: simulated (spec pseudo-code, VLEN = 1024)\n");
#else
    size_t vlenb = __riscv_vsetvlmax_e8m1();
    printf("# IME: VLEN = %zu bits\n", vlenb * 8);
    if (vlenb != 128) {     /* X100（VLEN = 256）も smt.vmadot を実行できるが、タイルが 4 × 8 × 4 になる */
        printf("# this core is not A100 (VLEN = 1024); IME is not available\n");
        exit(0);
    }
#endif
}

LP_IMPLS({ "i8_ime_16x32", LP_KIND_I8, &lp_ime, NULL });
