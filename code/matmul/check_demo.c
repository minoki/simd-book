/* 5.2.1 検証の方針を確かめる。ループ順序の違う 2 つの実装を、
 * 整数入力（完全一致を要求）と実数入力（相対誤差で判定）で参照実装と比べる。
 * ビルド: gcc -std=c17 -O2 check_demo.c ../common/matmul_ref.c -lm */
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include "../common/matmul_ref.h"

/* i-k-j 順。内側で c の行を連続に更新する。累算の順序は参照実装と同じ k の昇順 */
static void matmul_ikj(size_t l, size_t m, size_t n,
                       float c[restrict l][n],
                       const float a[restrict l][m],
                       const float b[restrict m][n])
{
    for (size_t i = 0; i < l; i++) {
        for (size_t j = 0; j < n; j++) c[i][j] = 0.0f;
        for (size_t k = 0; k < m; k++) {
            for (size_t j = 0; j < n; j++) {
                c[i][j] += a[i][k] * b[k][j];
            }
        }
    }
}

/* k を 4 本の部分和に分けて最後に足す。累算の順序が変わる */
static void matmul_split4(size_t l, size_t m, size_t n,
                          float c[restrict l][n],
                          const float a[restrict l][m],
                          const float b[restrict m][n])
{
    for (size_t i = 0; i < l; i++) {
        for (size_t j = 0; j < n; j++) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            size_t k = 0;
            for (; k + 4 <= m; k += 4) {
                s0 += a[i][k]     * b[k][j];
                s1 += a[i][k + 1] * b[k + 1][j];
                s2 += a[i][k + 2] * b[k + 2][j];
                s3 += a[i][k + 3] * b[k + 3][j];
            }
            for (; k < m; k++) s0 += a[i][k] * b[k][j];
            c[i][j] = (s0 + s1) + (s2 + s3);
        }
    }
}

int main(void)
{
    const size_t l = 61, m = 253, n = 97;      /* ブロックサイズと素な値 */
    float (*a)[m] = malloc(sizeof(float[l][m]));
    float (*b)[n] = malloc(sizeof(float[m][n]));
    float (*ref)[n] = malloc(sizeof(float[l][n]));
    float (*c1)[n] = malloc(sizeof(float[l][n]));
    float (*c2)[n] = malloc(sizeof(float[l][n]));

    printf("%-10s %-10s %-14s %s\n", "input", "impl", "exact", "max rel. error");
    fill_small_int(l * m, &a[0][0], 1);
    fill_small_int(m * n, &b[0][0], 2);
    matmul_ref(l, m, n, ref, a, b);
    matmul_ikj(l, m, n, c1, a, b);
    matmul_split4(l, m, n, c2, a, b);
    printf("%-10s %-10s %-14s %.3g\n", "small int", "ikj", exactly_equal(l * n, &c1[0][0], &ref[0][0]) ? "yes" : "NO", max_relative_error(l * n, &c1[0][0], &ref[0][0]));
    printf("%-10s %-10s %-14s %.3g\n", "small int", "split4", exactly_equal(l * n, &c2[0][0], &ref[0][0]) ? "yes" : "NO", max_relative_error(l * n, &c2[0][0], &ref[0][0]));

    fill_random(l * m, &a[0][0], 3);
    fill_random(m * n, &b[0][0], 4);
    matmul_ref(l, m, n, ref, a, b);
    matmul_ikj(l, m, n, c1, a, b);
    matmul_split4(l, m, n, c2, a, b);
    printf("%-10s %-10s %-14s %.3g\n", "random", "ikj", exactly_equal(l * n, &c1[0][0], &ref[0][0]) ? "yes" : "no", max_relative_error(l * n, &c1[0][0], &ref[0][0]));
    printf("%-10s %-10s %-14s %.3g\n", "random", "split4", exactly_equal(l * n, &c2[0][0], &ref[0][0]) ? "yes" : "no", max_relative_error(l * n, &c2[0][0], &ref[0][0]));
    printf("(m * FLT_EPSILON = %.3g)\n", (double)m * FLT_EPSILON);
    free(a); free(b); free(ref); free(c1); free(c2);
    return 0;
}
