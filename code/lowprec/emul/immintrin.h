/* 検証専用：x86 の実機も SDE もない環境で、x86 のカーネルの「論理」を確かめるための
 * <immintrin.h> の代用品。本文のカーネルが使う intrinsics だけを、SDM の疑似コードの通りに
 * スカラーの C で書いたもの。-I lowprec/emul を付けてネイティブ（aarch64 など）でビルドする。
 *
 * 確かめられるのはパッキングのレイアウト、添字、補正項の計算であって、
 * 命令そのものの挙動ではない（ここに書いた解釈が正しいかどうかは、SDE か実機でしか分からない）。 */
#ifndef SIMDBOOK_EMUL_IMMINTRIN_H
#define SIMDBOOK_EMUL_IMMINTRIN_H

#include <math.h>
#include <stdint.h>
#include <string.h>

/* GCC のベクトル拡張で、本物と同じく 64 バイトの型にする（C のキャストで相互に変換できる） */
typedef long long __m512i __attribute__((vector_size(64), may_alias));
typedef float __m512 __attribute__((vector_size(64), may_alias));
typedef uint16_t __m512bh __attribute__((vector_size(64), may_alias));

#define EMUL static inline __attribute__((unused))

EMUL __m512i _mm512_setzero_si512(void) { __m512i r = { 0 }; return r; }
EMUL __m512 _mm512_setzero_ps(void) { __m512 r = { 0 }; return r; }
EMUL __m512i _mm512_loadu_si512(const void *p) { __m512i r; memcpy(&r, p, 64); return r; }
EMUL __m512 _mm512_loadu_ps(const void *p) { __m512 r; memcpy(&r, p, 64); return r; }
EMUL void _mm512_storeu_si512(void *p, __m512i x) { memcpy(p, &x, 64); }
EMUL void _mm512_storeu_ps(void *p, __m512 x) { memcpy(p, &x, 64); }

EMUL __m512i _mm512_set1_epi32(int32_t x)
{
    int32_t t[16];
    for (int i = 0; i < 16; i++) t[i] = x;
    return _mm512_loadu_si512(t);
}

EMUL __m512 _mm512_set1_ps(float x)
{
    float t[16];
    for (int i = 0; i < 16; i++) t[i] = x;
    return _mm512_loadu_ps(t);
}

EMUL __m512 _mm512_add_ps(__m512 a, __m512 b) { return a + b; }

EMUL __m512 _mm512_fmadd_ps(__m512 a, __m512 b, __m512 c)
{
    float x[16], y[16], z[16];
    memcpy(x, &a, 64); memcpy(y, &b, 64); memcpy(z, &c, 64);
    for (int i = 0; i < 16; i++) z[i] = fmaf(x[i], y[i], z[i]);
    return _mm512_loadu_ps(z);
}

/* VPDPBUSD：src1 のバイトを符号なし、src2 のバイトを符号付きとして 4 個ずつ積和（SDM Vol. 2C） */
EMUL __m512i _mm512_dpbusd_epi32(__m512i src, __m512i a, __m512i b)
{
    int32_t d[16];
    uint8_t x[64];
    int8_t y[64];
    memcpy(d, &src, 64); memcpy(x, &a, 64); memcpy(y, &b, 64);
    for (int i = 0; i < 16; i++)
        for (int t = 0; t < 4; t++)
            d[i] += (int32_t)x[4 * i + t] * (int32_t)y[4 * i + t];   /* 和は 32bit で回り込む */
    return _mm512_loadu_si512(d);
}

static inline float emul_bf16(uint16_t h)
{
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* VDPBF16PS：bf16 の組 (2i, 2i+1) の内積を f32 に足す。奇数番目を先に足す（SDM Vol. 2C） */
EMUL __m512 _mm512_dpbf16_ps(__m512 src, __m512bh a, __m512bh b)
{
    float d[16];
    uint16_t x[32], y[32];
    memcpy(d, &src, 64); memcpy(x, &a, 64); memcpy(y, &b, 64);
    for (int i = 0; i < 16; i++) {
        d[i] = fmaf(emul_bf16(x[2 * i + 1]), emul_bf16(y[2 * i + 1]), d[i]);
        d[i] = fmaf(emul_bf16(x[2 * i]), emul_bf16(y[2 * i]), d[i]);
    }
    return _mm512_loadu_ps(d);
}

#undef EMUL
#endif
