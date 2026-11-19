/* 外側 5 重ループとパッキング。第5.6節の擬似コードをそのまま C にしたもの。
 * -fopenmp を付けてビルドすると ic ループをスレッドで分ける（第5.10節）。 */
#include "framework.h"
#include <stdlib.h>
#include <string.h>
#include "../common/aligned.h"

struct blocking matmul_blocking = { .mc = 128, .kc = 256, .nc = 2048 };

static size_t min_size(size_t x, size_t y) { return x < y ? x : y; }
static size_t round_up(size_t x, size_t r) { return (x + r - 1) / r * r; }

static float *alloc_panel(size_t count)
{
    /* 64 バイト（キャッシュライン）に揃える。カーネルが末尾を少し読み過ぎても
     * よいように 16 要素の余白を付ける */
    size_t bytes = round_up((count + 16) * sizeof(float), 64);
    return alloc_aligned(64, bytes);
}

// ANCHOR: pack
/* A[0:mc][0:kc]（行の間隔 lda）を mr 行ずつのパネルに詰める。
 * パネルの中では k ごとに mr 要素が連続する。はみ出した行は 0 で埋める */
static void pack_a(size_t mc, size_t kc, const float *a, size_t lda,
                   size_t mr, float *restrict ap)
{
    for (size_t ir = 0; ir < mc; ir += mr) {
        for (size_t p = 0; p < kc; p++) {
            for (size_t i = 0; i < mr; i++) {
                *ap++ = ir + i < mc ? a[(ir + i) * lda + p] : 0.0f;
            }
        }
    }
}

/* B[0:kc][0:nc]（行の間隔 ldb）を nr 列ずつのパネルに詰める。
 * パネルの中では k ごとに nr 要素が連続する。はみ出した列は 0 で埋める */
static void pack_b(size_t kc, size_t nc, const float *b, size_t ldb,
                   size_t nr, float *restrict bp)
{
    for (size_t jr = 0; jr < nc; jr += nr) {
        float *dst = bp + jr * kc;
        for (size_t p = 0; p < kc; p++) {
            for (size_t j = 0; j < nr; j++) {
                *dst++ = jr + j < nc ? b[p * ldb + jr + j] : 0.0f;
            }
        }
    }
}
// ANCHOR_END: pack

// ANCHOR: edge
/* C の端のブロック。一時バッファに有効な部分を写してからカーネルを呼び、
 * 有効な部分だけを書き戻す（第5.9節のゼロパディング） */
static void edge_block(const struct ukernel *uk, size_t kc,
                       const float *ap, const float *bp,
                       float *c, size_t ldc, size_t mv, size_t nv, float *tmp)
{
    size_t mr = uk->mr, nr = uk->nr;
    memset(tmp, 0, mr * nr * sizeof(float));
    for (size_t i = 0; i < mv; i++) {
        memcpy(tmp + i * nr, c + i * ldc, nv * sizeof(float));
    }
    uk->fn(kc, ap, bp, tmp, nr);
    for (size_t i = 0; i < mv; i++) {
        memcpy(c + i * ldc, tmp + i * nr, nv * sizeof(float));
    }
}
// ANCHOR_END: edge

// ANCHOR: loops
void matmul_blis(const struct ukernel *uk,
                 size_t l, size_t m, size_t n,
                 float c[restrict l][n],
                 const float a[restrict l][m],
                 const float b[restrict m][n])
{
    const size_t mr = uk->mr, nr = uk->nr;
    const size_t mc = round_up(matmul_blocking.mc, mr);
    const size_t nc = round_up(matmul_blocking.nc, nr);
    const size_t kc = matmul_blocking.kc;

    memset(c, 0, l * n * sizeof(float));
    float *bp = alloc_panel(kc * nc);

    for (size_t jc = 0; jc < n; jc += nc) {
        size_t nc_ = min_size(nc, n - jc);
        for (size_t pc = 0; pc < m; pc += kc) {
            size_t kc_ = min_size(kc, m - pc);      /* k 方向の端数はここで吸収 */
            pack_b(kc_, nc_, &b[pc][jc], n, nr, bp);

            #pragma omp parallel
            {
                /* A のパッキング先と端の一時バッファはスレッドごとに持つ */
                float *ap = alloc_panel(mc * kc);
                float *tmp = alloc_panel(mr * nr);
                #pragma omp for schedule(dynamic)
                for (size_t ic = 0; ic < l; ic += mc) {
                    size_t mc_ = min_size(mc, l - ic);
                    pack_a(mc_, kc_, &a[ic][pc], m, mr, ap);
                    for (size_t jr = 0; jr < nc_; jr += nr) {
                        for (size_t ir = 0; ir < mc_; ir += mr) {
                            const float *a_panel = ap + ir * kc_;
                            const float *b_panel = bp + jr * kc_;
                            float *cb = &c[ic + ir][jc + jr];
                            size_t mv = min_size(mr, mc_ - ir);
                            size_t nv = min_size(nr, nc_ - jr);
                            if (mv == mr && nv == nr) {
                                uk->fn(kc_, a_panel, b_panel, cb, n);
                            } else {
                                edge_block(uk, kc_, a_panel, b_panel, cb, n, mv, nv, tmp);
                            }
                        }
                    }
                }
                free_aligned(ap);
                free_aligned(tmp);
            }
        }
    }
    free_aligned(bp);
}
// ANCHOR_END: loops
