/* 6.2 plain C の段階的最適化。どの段階も、自動ベクトル化あり／なしの
 * 2 通りでビルドして測る（Makefile の bench-autovec） */
#include <stdio.h>
#include <string.h>
#include "bench_matmul.h"

/* 0. 出発点：ijk 順（scalar.c と同じもの） */
static void matmul_ijk(size_t l, size_t m, size_t n,
                       float c[restrict l][n],
                       const float a[restrict l][m],
                       const float b[restrict m][n])
{
    for (size_t i = 0; i < l; i++) {
        for (size_t j = 0; j < n; j++) {
            float acc = 0.0f;
            for (size_t k = 0; k < m; k++) {
                acc += a[i][k] * b[k][j];
            }
            c[i][j] = acc;
        }
    }
}

// ANCHOR: ikj_alias
/* 1. ikj 順。restrict なし。本体は 2. と同じで、シグネチャだけが違う */
static void matmul_ikj_alias(size_t l, size_t m, size_t n,
                             float c[l][n],
                             const float a[l][m],
                             const float b[m][n])
{
    for (size_t i = 0; i < l; i++) {
        for (size_t j = 0; j < n; j++) {
            c[i][j] = 0.0f;
        }
        for (size_t k = 0; k < m; k++) {
            for (size_t j = 0; j < n; j++) {
                c[i][j] += a[i][k] * b[k][j];
            }
        }
    }
}
// ANCHOR_END: ikj_alias

// ANCHOR: ikj
/* 2. ikj 順。restrict あり */
static void matmul_ikj(size_t l, size_t m, size_t n,
                       float c[restrict l][n],
                       const float a[restrict l][m],
                       const float b[restrict m][n])
{
    for (size_t i = 0; i < l; i++) {
        for (size_t j = 0; j < n; j++) {
            c[i][j] = 0.0f;
        }
        for (size_t k = 0; k < m; k++) {
            for (size_t j = 0; j < n; j++) {
                c[i][j] += a[i][k] * b[k][j];
            }
        }
    }
}
// ANCHOR_END: ikj

static size_t min_size(size_t x, size_t y) { return x < y ? x : y; }

// ANCHOR: tiled
/* 3. タイリング。mc × kc × nc のブロックごとに ikj 順で回す */
enum { TILE_MC = 64, TILE_KC = 256, TILE_NC = 1024 };

static void matmul_tiled(size_t l, size_t m, size_t n,
                         float c[restrict l][n],
                         const float a[restrict l][m],
                         const float b[restrict m][n])
{
    memset(c, 0, l * n * sizeof(float));
    for (size_t jc = 0; jc < n; jc += TILE_NC) {
        size_t je = min_size(jc + TILE_NC, n);
        for (size_t pc = 0; pc < m; pc += TILE_KC) {
            size_t pe = min_size(pc + TILE_KC, m);
            for (size_t ic = 0; ic < l; ic += TILE_MC) {
                size_t ie = min_size(ic + TILE_MC, l);
                for (size_t i = ic; i < ie; i++) {
                    for (size_t k = pc; k < pe; k++) {
                        for (size_t j = jc; j < je; j++) {
                            c[i][j] += a[i][k] * b[k][j];
                        }
                    }
                }
            }
        }
    }
}
// ANCHOR_END: tiled

/* 4. の端数：MR の倍数に満たない行と、NR の倍数に満たない列を ikj 順で足す */
static void regblock_edges(size_t l, size_t m, size_t n,
                           float c[restrict l][n],
                           const float a[restrict l][m],
                           const float b[restrict m][n], size_t mr, size_t nr)
{
    size_t l0 = l / mr * mr, n0 = n / nr * nr;
    for (size_t i = 0; i < l; i++) {
        size_t j0 = i < l0 ? n0 : 0;
        for (size_t k = 0; k < m; k++) {
            for (size_t j = j0; j < n; j++) {
                c[i][j] += a[i][k] * b[k][j];
            }
        }
    }
}

// ANCHOR: regblock
/* 4. レジスタブロッキングを手で書く。C の MR × NR を局所配列に取る */
enum { MR = 4, NR = 16 };

static void matmul_regblock(size_t l, size_t m, size_t n,
                            float c[restrict l][n],
                            const float a[restrict l][m],
                            const float b[restrict m][n])
{
    memset(c, 0, l * n * sizeof(float));
    for (size_t pc = 0; pc < m; pc += TILE_KC) {
        size_t pe = min_size(pc + TILE_KC, m);
        for (size_t i = 0; i + MR <= l; i += MR) {
            for (size_t j = 0; j + NR <= n; j += NR) {
                float acc[MR][NR];
                for (size_t ii = 0; ii < MR; ii++)
                    for (size_t jj = 0; jj < NR; jj++)
                        acc[ii][jj] = c[i + ii][j + jj];
                for (size_t k = pc; k < pe; k++) {
                    for (size_t ii = 0; ii < MR; ii++)
                        for (size_t jj = 0; jj < NR; jj++)
                            acc[ii][jj] += a[i + ii][k] * b[k][j + jj];
                }
                for (size_t ii = 0; ii < MR; ii++)
                    for (size_t jj = 0; jj < NR; jj++)
                        c[i + ii][j + jj] = acc[ii][jj];
            }
        }
    }
    regblock_edges(l, m, n, c, a, b, MR, NR);
}
// ANCHOR_END: regblock

void matmul_describe(void) {}

MATMUL_IMPLS(
    { "ijk", matmul_ijk },
    { "ikj_alias", matmul_ikj_alias },
    { "ikj", matmul_ikj },
    { "tiled", matmul_tiled },
    { "regblock", matmul_regblock },
);
