/* 7.3 AVX-512 VNNI（VPDPBUSD）の int8 マイクロカーネル。-mavx512f -mavx512vnni でビルドする。
 * QEMU 8.2 では実行できない。検証は Intel SDE か実機で */
#include <string.h>
#include <immintrin.h>
#include "lowprec.h"

// ANCHOR: ukernel
/* mr = 14, nr = 32, G = 4。k の 4 個組ごとに、
 * A は 14 行 × 4 バイト（符号付き。1 行ずつ 16 レーンに配る）、
 * B は 32 列 × 4 バイト（128 を足して符号なしにしたもの。ZMM 2 本） */
static void ukernel_vnni_14x32(size_t kp, const void *restrict ap_,
                               const void *restrict bp_, void *restrict c_, size_t ldc)
{
    const int8_t *ap = ap_;
    const uint8_t *bp = bp_;
    int32_t *c = c_;
#define DECL(i) __m512i c##i##0 = _mm512_setzero_si512(), c##i##1 = _mm512_setzero_si512()
    DECL(0); DECL(1); DECL(2);  DECL(3);  DECL(4);  DECL(5);  DECL(6);
    DECL(7); DECL(8); DECL(9); DECL(10); DECL(11); DECL(12); DECL(13);
#undef DECL

    for (size_t k = 0; k < kp; k += 4) {
        __m512i b0 = _mm512_loadu_si512(bp), b1 = _mm512_loadu_si512(bp + 64);
        /* VPDPBUSD の第 2 オペランドが符号なし、第 3 オペランドが符号付き */
#define ROW(i)                                              \
        {                                                   \
            int32_t a4;                                     \
            memcpy(&a4, ap + 4 * i, 4);   /* a[i][k:k+4] */ \
            __m512i ai = _mm512_set1_epi32(a4);             \
            c##i##0 = _mm512_dpbusd_epi32(c##i##0, b0, ai); \
            c##i##1 = _mm512_dpbusd_epi32(c##i##1, b1, ai); \
        }
        ROW(0); ROW(1); ROW(2);  ROW(3);  ROW(4);  ROW(5);  ROW(6);
        ROW(7); ROW(8); ROW(9); ROW(10); ROW(11); ROW(12); ROW(13);
#undef ROW
        ap += 56;
        bp += 128;
    }

#define STORE(i)                                             \
    _mm512_storeu_si512(c + i * ldc,      c##i##0);          \
    _mm512_storeu_si512(c + i * ldc + 16, c##i##1)
    STORE(0); STORE(1); STORE(2);  STORE(3);  STORE(4);  STORE(5);  STORE(6);
    STORE(7); STORE(8); STORE(9); STORE(10); STORE(11); STORE(12); STORE(13);
#undef STORE
}
// ANCHOR_END: ukernel

/* B に 128 を足して符号なしにする。補正は lp_matmul_i8 が行う */
const struct lp_kernel lp_x86_vnni = {
    .mr = 14, .nr = 32, .g = 4, .type_a = LP_I8, .type_b = LP_U8, .fn = ukernel_vnni_14x32,
};
