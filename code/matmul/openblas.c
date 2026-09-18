/* 6.4 比較対象の OpenBLAS。cblas_sgemm を共通シグネチャで包む。
 * スレッド数は OPENBLAS_NUM_THREADS で指定する */
#include <stdio.h>
#include <cblas.h>
#include "bench_matmul.h"

char *openblas_get_config(void);
char *openblas_get_corename(void);

static void matmul_openblas(size_t l, size_t m, size_t n,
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
    printf("# OpenBLAS: %s (core: %s)\n", openblas_get_config(), openblas_get_corename());
}

MATMUL_IMPLS({ "openblas", matmul_openblas });
