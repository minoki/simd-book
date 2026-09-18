/* 8.5 Arm SME の f32 マイクロカーネル。clang で -march=armv9-a+sme を付けてビルドする。
 * Linux では qemu-aarch64 -cpu max で検証する。性能は Apple M4 Pro（macOS）で測る。
 * 第6章の枠組み（framework.c の 5 重ループとパッキング、bench_matmul.c）にそのまま乗せる。
 *
 * タイルの割り当て：f32 の ZA タイル 4 枚（ZA0.S〜ZA3.S。各 SVL/32 × SVL/32）を
 *   ZA0 | ZA1
 *   ----+----
 *   ZA2 | ZA3
 * と並べ、C の (2 × SVL/32) × (2 × SVL/32) のブロックを持つ */
#include <stdio.h>
#include <stdlib.h>
#include <arm_sme.h>
#include "../../matmul/bench_matmul.h"
#include "../../matmul/framework.h"

// ANCHOR: ukernel
/* __arm_locally_streaming：この関数は入口でストリーミングモードに入り、出口で出る。
 * __arm_new("za")：この関数は ZA を新しく使う（呼び出し元の ZA の中身は引き継がない） */
__arm_locally_streaming __arm_new("za")
static void ukernel_sme_f32(size_t kc, const float *restrict ap,
                            const float *restrict bp,
                            float *restrict c, size_t ldc)
{
    const uint32_t w = (uint32_t)svcntw();     /* ストリーミングモードでは SVL/32 */
    const svbool_t pg = svptrue_b32();

    /* C のブロックを、タイルの横のスライス（行）ごとに ZA へ読む */
    for (uint32_t i = 0; i < w; i++) {
        svld1_hor_za32(0, i, pg, c + i * ldc);
        svld1_hor_za32(1, i, pg, c + i * ldc + w);
        svld1_hor_za32(2, i, pg, c + (i + w) * ldc);
        svld1_hor_za32(3, i, pg, c + (i + w) * ldc + w);
    }

    for (size_t p = 0; p < kc; p++) {
        svfloat32_t a0 = svld1_f32(pg, ap), a1 = svld1_f32(pg, ap + w);   /* A の 1 列 */
        svfloat32_t b0 = svld1_f32(pg, bp), b1 = svld1_f32(pg, bp + w);   /* B の 1 行 */
        /* 外積をタイルに足し込む：ZA[i][j] += a[i] * b[j] */
        svmopa_za32_f32_m(0, pg, pg, a0, b0);
        svmopa_za32_f32_m(1, pg, pg, a0, b1);
        svmopa_za32_f32_m(2, pg, pg, a1, b0);
        svmopa_za32_f32_m(3, pg, pg, a1, b1);
        ap += 2 * w;
        bp += 2 * w;
    }

    for (uint32_t i = 0; i < w; i++) {
        svst1_hor_za32(0, i, pg, c + i * ldc);
        svst1_hor_za32(1, i, pg, c + i * ldc + w);
        svst1_hor_za32(2, i, pg, c + (i + w) * ldc);
        svst1_hor_za32(3, i, pg, c + (i + w) * ldc + w);
    }
}
// ANCHOR_END: ukernel

// ANCHOR: matmul
void matmul_sme(size_t l, size_t m, size_t n,
                float c[restrict l][n],
                const float a[restrict l][m],
                const float b[restrict m][n])
{
    /* svcntsw() はストリーミングモードの外からでも SVL/32 を返す */
    const size_t w = svcntsw();
    const struct ukernel uk = { .mr = 2 * w, .nr = 2 * w, .fn = ukernel_sme_f32 };
    matmul_blis(&uk, l, m, n, c, a, b);
}
// ANCHOR_END: matmul

void matmul_describe(void)
{
    if (!__arm_has_sme()) {
        printf("# SME is not available on this machine\n");
        exit(0);
    }
    printf("# SME: SVL = %zu bits, mr = nr = %zu\n", (size_t)svcntsb() * 8, 2 * (size_t)svcntsw());
}

MATMUL_IMPLS({ "sme_fmopa", matmul_sme });
