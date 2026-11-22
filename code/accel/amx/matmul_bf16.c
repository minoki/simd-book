/* 8.3 x86 AMX（AMX-BF16）の bf16 マイクロカーネル。-mamx-tile -mamx-bf16 でビルドする。
 * 実行は Intel SDE（sde64 -spr）か Sapphire Rapids 以降の実機で。QEMU 8.2 では動かない。
 * 第7章の lowprec の枠組み（パッキングとドライバ）に乗せる。
 *
 * タイルの割り当て（番号はコンパイル時定数なので、ここで固定する）:
 *   TMM0〜TMM3  C の 16 × 16（f32）を 2 × 2 枚。C の 32 × 32 のブロック
 *   TMM4, TMM5  A の 16 行 × 32 個（bf16）
 *   TMM6, TMM7  B の 16 組 × 16 列（bf16 の 2 個組。k と k+1 が隣り合う） */
#define _GNU_SOURCE     /* syscall() を -std=c17 でも見えるようにする */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <immintrin.h>
#include "../../lowprec/bench_lowprec.h"

// ANCHOR: xfd
/* 命令の意味を C で書いた代用品（lowprec/emul）でロジックだけ確かめるときは、許可を求めない */
#if defined(__linux__) && defined(__x86_64__) && !defined(SIMDBOOK_EMUL_IMMINTRIN_H)
#include <sys/syscall.h>
#include <unistd.h>
#define ARCH_REQ_XCOMP_PERM 0x1023
#define XFEATURE_XTILEDATA  18

/* Linux では、AMX のタイルの状態（XTILEDATA）は既定で使用が許可されていない。
 * 最初に使う前に、プロセスとして許可を求める。忘れると最初の AMX 命令で SIGILL になる */
static void request_amx_permission(void)
{
    if (syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) != 0) {
        perror("arch_prctl(ARCH_REQ_XCOMP_PERM)");
        exit(1);
    }
}
#else
static void request_amx_permission(void) {}
#endif
// ANCHOR_END: xfd

// ANCHOR: config
/* LDTILECFG に渡す 64 バイトの設定。タイルごとに行数と 1 行のバイト数を宣言する */
struct tilecfg {
    uint8_t palette_id;     /* 1 = 現行の AMX（8 本 × 最大 16 行 × 64 バイト） */
    uint8_t start_row;
    uint8_t reserved[14];
    uint16_t colsb[16];     /* 各タイルの 1 行のバイト数 */
    uint8_t rows[16];       /* 各タイルの行数 */
};

static void configure_tiles(void)
{
    struct tilecfg cfg = { .palette_id = 1 };
    for (int t = 0; t < 8; t++) {   /* 8 本とも 16 行 × 64 バイト */
        cfg.rows[t] = 16;
        cfg.colsb[t] = 64;
    }
    _tile_loadconfig(&cfg);
}
// ANCHOR_END: config

// ANCHOR: ukernel
/* mr = 32, nr = 32。A は k 方向 32 個ずつ（G = 32）、B は 2 個組（G = 2）で詰める。
 * k の 32 個ごとに、A のパネルは 32 行 × 64 バイト、B のパネルは 16 組 × 128 バイト */
static void ukernel_amx_32x32(size_t kp, const void *restrict ap_,
                              const void *restrict bp_, void *restrict c_, size_t ldc)
{
    const char *ap = ap_, *bp = bp_;
    float *c = c_;
    configure_tiles();
    _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
    for (size_t k = 0; k < kp; k += 32) {
        _tile_loadd(4, ap, 64);             /* A の 0〜15 行 */
        _tile_loadd(5, ap + 1024, 64);      /* A の 16〜31 行 */
        _tile_loadd(6, bp, 128);            /* B の 0〜15 列 */
        _tile_loadd(7, bp + 64, 128);       /* B の 16〜31 列 */
        _tile_dpbf16ps(0, 4, 6);            /* C[ 0:16][ 0:16] += A[ 0:16] · B[:, 0:16] */
        _tile_dpbf16ps(1, 4, 7);            /* C[ 0:16][16:32] */
        _tile_dpbf16ps(2, 5, 6);            /* C[16:32][ 0:16] */
        _tile_dpbf16ps(3, 5, 7);            /* C[16:32][16:32] */
        ap += 2048;
        bp += 2048;
    }
    _tile_stored(0, c,                  ldc * sizeof(float));
    _tile_stored(1, c + 16,             ldc * sizeof(float));
    _tile_stored(2, c + 16 * ldc,       ldc * sizeof(float));
    _tile_stored(3, c + 16 * ldc + 16,  ldc * sizeof(float));
    _tile_release();                        /* タイルの状態を手放す */
}
// ANCHOR_END: ukernel

static const struct lp_kernel lp_amx = {
    .mr = 32, .nr = 32, .g = 32, .g_b = 2,
    .type_a = LP_BF16, .type_b = LP_BF16, .fn = ukernel_amx_32x32,
};

void lp_describe(void)
{
    request_amx_permission();
}

LP_IMPLS({ "bf16_amx_32x32", LP_KIND_BF16, &lp_amx, NULL });
