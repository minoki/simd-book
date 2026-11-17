/* 6.4.6 比較対象の macOS の Accelerate。cblas_sgemm を共通シグネチャで包む。
 * Apple M4 では SME（第8章）を使うと言われている。
 * スレッド数は VECLIB_MAXIMUM_THREADS で制限する（指定しなければ Accelerate 任せ）。
 *
 * ビルド: clang -std=c17 -O3 accelerate.c bench_matmul.c framework.c \
 *             ../common/matmul_ref.c ../common/bench.c -framework Accelerate */
#define ACCELERATE_NEW_LAPACK   /* macOS 13.3 以降の新しいヘッダを使う */
#include <stdio.h>
#include <stdlib.h>
#include <Accelerate/Accelerate.h>
#include "bench_matmul.h"

static void matmul_accelerate(size_t l, size_t m, size_t n,
                              float c[restrict l][n],
                              const float a[restrict l][m],
                              const float b[restrict m][n])
{
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)l, (int)n, (int)m, 1.0f, &a[0][0], (int)m,
                &b[0][0], (int)n, 0.0f, &c[0][0], (int)n);
}

void matmul_describe(void)
{
    const char *t = getenv("VECLIB_MAXIMUM_THREADS");
    printf("# Accelerate: VECLIB_MAXIMUM_THREADS=%s\n", t ? t : "(unset)");
}

MATMUL_IMPLS({ "accelerate", matmul_accelerate });
