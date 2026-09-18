/* 6.3 x86 AVX-512 マイクロカーネル。-mavx512f でビルドする。
 * QEMU 8.2 では実行できないので、検証は Intel SDE で行う（付録 A.4） */
#include <immintrin.h>
#include "bench_matmul.h"
#include "framework.h"

// ANCHOR: ukernel
/* mr = 14, nr = 32。アキュムレータは ZMM が 28 本（14 行 × 2 本） */
static void ukernel_avx512_14x32(size_t kc, const float *restrict ap,
                                 const float *restrict bp,
                                 float *restrict c, size_t ldc)
{
#define DECL(i) __m512 c##i##0 = _mm512_setzero_ps(), c##i##1 = _mm512_setzero_ps()
    DECL(0); DECL(1); DECL(2);  DECL(3);  DECL(4);  DECL(5);  DECL(6);
    DECL(7); DECL(8); DECL(9); DECL(10); DECL(11); DECL(12); DECL(13);
#undef DECL

    for (size_t p = 0; p < kc; p++) {
        __m512 b0 = _mm512_loadu_ps(bp), b1 = _mm512_loadu_ps(bp + 16);
#define ROW(i)                                           \
        {                                                \
            __m512 ai = _mm512_set1_ps(ap[i]);           \
            c##i##0 = _mm512_fmadd_ps(ai, b0, c##i##0);  \
            c##i##1 = _mm512_fmadd_ps(ai, b1, c##i##1);  \
        }
        ROW(0); ROW(1); ROW(2);  ROW(3);  ROW(4);  ROW(5);  ROW(6);
        ROW(7); ROW(8); ROW(9); ROW(10); ROW(11); ROW(12); ROW(13);
#undef ROW
        ap += 14;
        bp += 32;
    }

#define STORE(i)                                                                  \
    _mm512_storeu_ps(c + i * ldc,      _mm512_add_ps(_mm512_loadu_ps(c + i * ldc),      c##i##0)); \
    _mm512_storeu_ps(c + i * ldc + 16, _mm512_add_ps(_mm512_loadu_ps(c + i * ldc + 16), c##i##1))
    STORE(0); STORE(1); STORE(2);  STORE(3);  STORE(4);  STORE(5);  STORE(6);
    STORE(7); STORE(8); STORE(9); STORE(10); STORE(11); STORE(12); STORE(13);
#undef STORE
}
// ANCHOR_END: ukernel

static const struct ukernel uk = { .mr = 14, .nr = 32, .fn = ukernel_avx512_14x32 };

/* 第7章の比較でも使うので static にしない */
void matmul_avx512(size_t l, size_t m, size_t n,
                   float c[restrict l][n],
                   const float a[restrict l][m],
                   const float b[restrict m][n])
{
    matmul_blis(&uk, l, m, n, c, a, b);
}

void matmul_describe(void) {}

MATMUL_IMPLS({ "avx512_14x32", matmul_avx512 });
