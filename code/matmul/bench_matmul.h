/* 検証・計測ドライバ（bench_matmul.c）と各実装のファイルの間の約束 */
#ifndef SIMDBOOK_BENCH_MATMUL_H
#define SIMDBOOK_BENCH_MATMUL_H

#include <stddef.h>

/* 全実装の共通シグネチャ（第5.1.3節） */
typedef void matmul_fn(size_t l, size_t m, size_t n,
                       float c[restrict l][n],
                       const float a[restrict l][m],
                       const float b[restrict m][n]);

struct matmul_impl {
    const char *name;
    matmul_fn *fn;
};

/* 実装のファイルが定義する */
extern const struct matmul_impl matmul_impls[];
extern const size_t matmul_n_impls;
void matmul_describe(void);   /* ベクトル長など、測定環境の情報を "# " 付きで印字する */

#define MATMUL_IMPLS(...)                                                   \
    const struct matmul_impl matmul_impls[] = { __VA_ARGS__ };             \
    const size_t matmul_n_impls = sizeof matmul_impls / sizeof matmul_impls[0]

#endif
