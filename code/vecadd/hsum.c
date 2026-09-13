/* 4.7.5 最後に横方向へ潰す。1 本のベクトルアキュムレータで総和を取り、
 * 最後の水平加算を ISA ごとに書く。どのターゲットでもこの 1 ファイルをビルドできる。 */
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

#if defined(__x86_64__)
#include <immintrin.h>
// ANCHOR: x86
/* 専用命令がないので、レーンをまたぐ操作を段階的に重ねる */
__attribute__((target("avx")))
static inline float hsum_avx(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);          // 128 bit の境界をまたぐのはここ
    __m128 s = _mm_add_ps(lo, hi);                     // 4 要素にする
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));            // 2 要素にする
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));        // 1 要素にする
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx")))
float sum_simd(size_t n, const float a[n])
{
    __m256 acc = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_add_ps(acc, _mm256_loadu_ps(a + i));
    }
    float s = hsum_avx(acc);
    for (; i < n; i++) {
        s += a[i];
    }
    return s;
}
// ANCHOR_END: x86
#define ISA "AVX"

#elif defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
// ANCHOR: sve
float sum_simd(size_t n, const float a[n])
{
    svfloat32_t acc = svdup_f32(0.0f);
    for (size_t i = 0; i < n; i += svcntw()) {
        svbool_t pg = svwhilelt_b32((uint64_t)i, (uint64_t)n);
        acc = svadd_f32_m(pg, acc, svld1_f32(pg, a + i));   // _m: マスク外の acc は保つ
    }
    return svaddv_f32(svptrue_b32(), acc);                   // 1 命令で全レーンの和
}
// ANCHOR_END: sve
#define ISA "SVE"

#elif defined(__aarch64__)
#include <arm_neon.h>
// ANCHOR: neon
float sum_simd(size_t n, const float a[n])
{
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        acc = vaddq_f32(acc, vld1q_f32(a + i));
    }
    float s = vaddvq_f32(acc);                               // 1 命令で全レーンの和
    for (; i < n; i++) {
        s += a[i];
    }
    return s;
}
// ANCHOR_END: neon
#define ISA "NEON"

#elif defined(__riscv_v_intrinsic)
#include <riscv_vector.h>
// ANCHOR: rvv
float sum_simd(size_t n, const float a[n])
{
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t acc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    for (size_t i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vfloat32m1_t v = __riscv_vle32_v_f32m1(a + i, vl);
        acc = __riscv_vfadd_vv_f32m1_tu(acc, acc, v, vl);    // _tu: vl より後ろの acc は保つ
        i += vl;
    }
    /* 順序を問わない vfredusum と、順序を保証する vfredosum が別の命令として用意されている */
    vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t r = __riscv_vfredusum_vs_f32m1_f32m1(acc, zero, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(r);
}
// ANCHOR_END: rvv
#define ISA "RVV"
#endif

int main(void)
{
    static const size_t sizes[] = {0, 1, 5, 8, 16, 17, 100, 1001};
    int bad = 0;
    for (size_t t = 0; t < sizeof sizes / sizeof sizes[0]; t++) {
        size_t n = sizes[t];
        float *a = malloc((n + 1) * sizeof *a);
        float ref = 0.0f;
        for (size_t i = 0; i < n; i++) {
            a[i] = (float)(i % 7) - 3.0f;   /* 小さな整数なら順序によらず正確 */
            ref += a[i];
        }
        float s = sum_simd(n, a);
        if (s != ref) {
            printf("n=%zu: got %g, expected %g\n", n, s, ref);
            bad = 1;
        }
        free(a);
    }
    printf("hsum (%s)   %s\n", ISA, bad ? "NG" : "OK");
    return bad;
}
