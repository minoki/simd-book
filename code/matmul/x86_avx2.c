/* 6.3 x86 AVX2 マイクロカーネル。-mavx2 -mfma でビルドする */
#include <immintrin.h>
#include "bench_matmul.h"
#include "framework.h"

// ANCHOR: ukernel
/* mr = 8, nr = 8。YMM は f32 で 8 レーンなので、C の 1 行がちょうど 1 本 */
static void ukernel_avx2_8x8(size_t kc, const float *restrict ap,
                             const float *restrict bp,
                             float *restrict c, size_t ldc)
{
    __m256 c0 = _mm256_setzero_ps(), c1 = c0, c2 = c0, c3 = c0,
           c4 = c0, c5 = c0, c6 = c0, c7 = c0;

    for (size_t p = 0; p < kc; p++) {
        __m256 b = _mm256_loadu_ps(bp);                  /* B の 1 行 8 要素 */
        /* A の i 番目の要素を 8 レーンに配ってから積和する */
#define ROW(i) c##i = _mm256_fmadd_ps(_mm256_broadcast_ss(ap + i), b, c##i)
        ROW(0); ROW(1); ROW(2); ROW(3); ROW(4); ROW(5); ROW(6); ROW(7);
#undef ROW
        ap += 8;
        bp += 8;
    }

#define STORE(i) \
    _mm256_storeu_ps(c + i * ldc, _mm256_add_ps(_mm256_loadu_ps(c + i * ldc), c##i))
    STORE(0); STORE(1); STORE(2); STORE(3); STORE(4); STORE(5); STORE(6); STORE(7);
#undef STORE
}
// ANCHOR_END: ukernel

// ANCHOR: ukernel_6x16
/* mr = 6, nr = 16。BLIS の Haswell 向けと同じ形。アキュムレータ 12 本、B 用 2 本 */
static void ukernel_avx2_6x16(size_t kc, const float *restrict ap,
                              const float *restrict bp,
                              float *restrict c, size_t ldc)
{
#define DECL(i) __m256 c##i##0 = _mm256_setzero_ps(), c##i##1 = _mm256_setzero_ps()
    DECL(0); DECL(1); DECL(2); DECL(3); DECL(4); DECL(5);
#undef DECL

    for (size_t p = 0; p < kc; p++) {
        __m256 b0 = _mm256_loadu_ps(bp), b1 = _mm256_loadu_ps(bp + 8);
#define ROW(i)                                           \
        {                                                \
            __m256 ai = _mm256_broadcast_ss(ap + i);     \
            c##i##0 = _mm256_fmadd_ps(ai, b0, c##i##0);  \
            c##i##1 = _mm256_fmadd_ps(ai, b1, c##i##1);  \
        }
        ROW(0); ROW(1); ROW(2); ROW(3); ROW(4); ROW(5);
#undef ROW
        ap += 6;
        bp += 16;
    }

#define STORE(i)                                                                  \
    _mm256_storeu_ps(c + i * ldc,     _mm256_add_ps(_mm256_loadu_ps(c + i * ldc),     c##i##0)); \
    _mm256_storeu_ps(c + i * ldc + 8, _mm256_add_ps(_mm256_loadu_ps(c + i * ldc + 8), c##i##1))
    STORE(0); STORE(1); STORE(2); STORE(3); STORE(4); STORE(5);
#undef STORE
}
// ANCHOR_END: ukernel_6x16

static const struct ukernel uk_8x8 = { .mr = 8, .nr = 8, .fn = ukernel_avx2_8x8 };
static const struct ukernel uk_6x16 = { .mr = 6, .nr = 16, .fn = ukernel_avx2_6x16 };

static void matmul_avx2_8x8(size_t l, size_t m, size_t n,
                            float c[restrict l][n],
                            const float a[restrict l][m],
                            const float b[restrict m][n])
{
    matmul_blis(&uk_8x8, l, m, n, c, a, b);
}

static void matmul_avx2_6x16(size_t l, size_t m, size_t n,
                             float c[restrict l][n],
                             const float a[restrict l][m],
                             const float b[restrict m][n])
{
    matmul_blis(&uk_6x16, l, m, n, c, a, b);
}

void matmul_describe(void) {}

MATMUL_IMPLS({ "avx2_8x8", matmul_avx2_8x8 },
             { "avx2_6x16", matmul_avx2_6x16 });
