/* 4.2 x86 の SIMD intrinsics。SSE / AVX / AVX-512 の 3 通り。
 * 関数ごとに target 属性で命令セットを有効にしているので、
 * -mavx2 などを付けずにビルドできる。 */
#include <stddef.h>
#include <immintrin.h>
#include "check.h"

// ANCHOR: sse
void vecadd_sse(size_t n, float c[restrict n], const float a[restrict n], const float b[restrict n])
{
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m128 va = _mm_loadu_ps(a + i);
        __m128 vb = _mm_loadu_ps(b + i);
        _mm_storeu_ps(c + i, _mm_add_ps(va, vb));
    }
    for (; i < n; i++) {           // 剰余はスカラーで
        c[i] = a[i] + b[i];
    }
}
// ANCHOR_END: sse

// ANCHOR: avx
__attribute__((target("avx2")))
void vecadd_avx(size_t n, float c[restrict n], const float a[restrict n], const float b[restrict n])
{
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        _mm256_storeu_ps(c + i, _mm256_add_ps(va, vb));
    }
    if (i < n) {                   // 剰余は maskload / maskstore で
        // 各レーンの最上位ビットが立っていれば有効。rem 個のレーンだけ立てる
        __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32((int)(n - i)), lane);
        __m256 va = _mm256_maskload_ps(a + i, mask);
        __m256 vb = _mm256_maskload_ps(b + i, mask);
        _mm256_maskstore_ps(c + i, mask, _mm256_add_ps(va, vb));
    }
}
// ANCHOR_END: avx

// ANCHOR: avx512
__attribute__((target("avx512f")))
void vecadd_avx512(size_t n, float c[restrict n], const float a[restrict n], const float b[restrict n])
{
    for (size_t i = 0; i < n; i += 16) {
        size_t rem = n - i;
        __mmask16 m = rem >= 16 ? 0xFFFF : _cvtu32_mask16((1u << rem) - 1);
        __m512 va = _mm512_maskz_loadu_ps(m, a + i);
        __m512 vb = _mm512_maskz_loadu_ps(m, b + i);
        _mm512_mask_storeu_ps(c + i, m, _mm512_add_ps(va, vb));
    }
}
// ANCHOR_END: avx512

int main(void)
{
    int bad = check_vecadd("sse", vecadd_sse) | check_vecadd("avx", vecadd_avx);
#ifndef SKIP_AVX512   /* QEMU (TCG) は AVX-512 を実行できないので、Makefile では飛ばす */
    bad |= check_vecadd("avx512", vecadd_avx512);
#endif
    return bad;
}
