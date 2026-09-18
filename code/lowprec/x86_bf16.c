/* 7.2 AVX-512 BF16（VDPBF16PS）の bf16 マイクロカーネル。-mavx512f -mavx512bf16 でビルドする。
 * QEMU 8.2 では実行できない。検証は Intel SDE か実機（Zen 4 など）で */
#include <string.h>
#include <immintrin.h>
#include "lowprec.h"

// ANCHOR: ukernel
/* mr = 14, nr = 32, G = 2。k の 2 個組ごとに、
 * A は 14 行 × 2 個（4 バイト。1 行ずつ 16 レーンに配る）、
 * B は 32 列 × 2 個（ZMM 2 本）。各レーンは「列 j の k と k+1」の組 */
static void ukernel_dpbf16_14x32(size_t kp, const void *restrict ap_,
                                 const void *restrict bp_, void *restrict c_, size_t ldc)
{
    const uint16_t *ap = ap_, *bp = bp_;
    float *c = c_;
#define DECL(i) __m512 c##i##0 = _mm512_setzero_ps(), c##i##1 = _mm512_setzero_ps()
    DECL(0); DECL(1); DECL(2);  DECL(3);  DECL(4);  DECL(5);  DECL(6);
    DECL(7); DECL(8); DECL(9); DECL(10); DECL(11); DECL(12); DECL(13);
#undef DECL

    for (size_t k = 0; k < kp; k += 2) {
        __m512bh b0 = (__m512bh)_mm512_loadu_si512(bp);
        __m512bh b1 = (__m512bh)_mm512_loadu_si512(bp + 32);
#define ROW(i)                                                    \
        {                                                         \
            int32_t a2;                                           \
            memcpy(&a2, ap + 2 * i, 4);   /* a[i][k], a[i][k+1] */ \
            __m512bh ai = (__m512bh)_mm512_set1_epi32(a2);        \
            c##i##0 = _mm512_dpbf16_ps(c##i##0, b0, ai);          \
            c##i##1 = _mm512_dpbf16_ps(c##i##1, b1, ai);          \
        }
        ROW(0); ROW(1); ROW(2);  ROW(3);  ROW(4);  ROW(5);  ROW(6);
        ROW(7); ROW(8); ROW(9); ROW(10); ROW(11); ROW(12); ROW(13);
#undef ROW
        ap += 28;
        bp += 64;
    }

#define STORE(i)                                        \
    _mm512_storeu_ps(c + i * ldc,      c##i##0);        \
    _mm512_storeu_ps(c + i * ldc + 16, c##i##1)
    STORE(0); STORE(1); STORE(2);  STORE(3);  STORE(4);  STORE(5);  STORE(6);
    STORE(7); STORE(8); STORE(9); STORE(10); STORE(11); STORE(12); STORE(13);
#undef STORE
}
// ANCHOR_END: ukernel

const struct lp_kernel lp_x86_dpbf16 = {
    .mr = 14, .nr = 32, .g = 2, .type_a = LP_BF16, .type_b = LP_BF16, .fn = ukernel_dpbf16_14x32,
};
