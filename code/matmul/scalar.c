/* 6.1 スカラー基準実装。-fno-tree-vectorize（gcc）／-fno-vectorize（clang）付きで
 * ビルドして、以降の実装の「1.0 倍」とする */
#include <stdio.h>
#include "bench_matmul.h"

// ANCHOR: scalar
void matmul_scalar(size_t l, size_t m, size_t n,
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
// ANCHOR_END: scalar

void matmul_describe(void) {}

MATMUL_IMPLS({ "scalar", matmul_scalar });
