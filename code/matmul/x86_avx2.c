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

static const struct ukernel uk = { .mr = 8, .nr = 8, .fn = ukernel_avx2_8x8 };

static void matmul_avx2(size_t l, size_t m, size_t n,
                        float c[restrict l][n],
                        const float a[restrict l][m],
                        const float b[restrict m][n])
{
    matmul_blis(&uk, l, m, n, c, a, b);
}

void matmul_describe(void) {}

MATMUL_IMPLS({ "avx2_8x8", matmul_avx2 });
