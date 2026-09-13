/* 4.7 総和 (reduction)。アキュムレータの本数を 1 / 2 / 4 / 8 / 16 と変えて測る。
 * ビルド: gcc -std=c17 -O3 -fopenmp-simd sum.c ../common/bench.c */
#include "../common/bench.h"   /* 先頭で include する（POSIX の機能テストマクロのため） */
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <arm_neon.h>

// ANCHOR: scalar
float sum_scalar(size_t n, const float a[n])
{
    float acc = 0.0f;
    for (size_t i = 0; i < n; i++) {
        acc += a[i];
    }
    return acc;
}
// ANCHOR_END: scalar

// ANCHOR: omp
float sum_omp(size_t n, const float a[n])
{
    float acc = 0.0f;
    #pragma omp simd reduction(+:acc)
    for (size_t i = 0; i < n; i++) {
        acc += a[i];
    }
    return acc;
}
// ANCHOR_END: omp

// ANCHOR: neon1
float sum_neon1(size_t n, const float a[n])
{
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        acc = vaddq_f32(acc, vld1q_f32(a + i));
    }
    float s = vaddvq_f32(acc);            // 最後に 4 レーンを横方向へ潰す
    for (; i < n; i++) {
        s += a[i];
    }
    return s;
}
// ANCHOR_END: neon1

// ANCHOR: neon4
float sum_neon4(size_t n, const float a[n])
{
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = vaddq_f32(acc0, vld1q_f32(a + i));      // 4 本の独立な依存チェーン
        acc1 = vaddq_f32(acc1, vld1q_f32(a + i + 4));
        acc2 = vaddq_f32(acc2, vld1q_f32(a + i + 8));
        acc3 = vaddq_f32(acc3, vld1q_f32(a + i + 12));
    }
    acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    float s = vaddvq_f32(acc0);
    for (; i < n; i++) {
        s += a[i];
    }
    return s;
}
// ANCHOR_END: neon4

// ANCHOR: neonk
/* 一般の k 本。static inline にして定数の k で呼べば、
 * コンパイラが内側の for を展開して acc[] をレジスタに割り当てる。 */
static inline float sum_neon_k(size_t n, const float a[n], const int k)
{
    float32x4_t acc[16];
    for (int j = 0; j < k; j++) {
        acc[j] = vdupq_n_f32(0.0f);
    }
    const size_t step = 4 * (size_t)k;
    size_t i = 0;
    for (; i + step <= n; i += step) {
        for (int j = 0; j < k; j++) {
            acc[j] = vaddq_f32(acc[j], vld1q_f32(a + i + 4 * (size_t)j));
        }
    }
    for (int j = 1; j < k; j++) {
        acc[0] = vaddq_f32(acc[0], acc[j]);
    }
    float s = vaddvq_f32(acc[0]);
    for (; i < n; i++) {
        s += a[i];
    }
    return s;
}
float sum_neon2(size_t n, const float a[n])  { return sum_neon_k(n, a, 2); }
float sum_neon8(size_t n, const float a[n])  { return sum_neon_k(n, a, 8); }
float sum_neon16(size_t n, const float a[n]) { return sum_neon_k(n, a, 16); }
// ANCHOR_END: neonk

/* ---- 以下、検証と計測 ---- */

typedef float sum_fn(size_t n, const float a[n]);

struct job {
    sum_fn *f;
    size_t n;
    const float *a;
    int calls;
    float result;
};

static void run_job(void *p)
{
    struct job *j = p;
    float s = 0.0f;
    for (int c = 0; c < j->calls; c++) {
        s += j->f(j->n, j->a);
        do_not_optimize(&s);
    }
    j->result = s;
}

int main(int argc, char **argv)
{
    size_t n = argc > 1 ? strtoull(argv[1], NULL, 10) : 4096;   // 4096 × 4 B = 16 KiB。L1 に収まる
    float *a = malloc(n * sizeof *a);
    unsigned x = 12345;
    double ref = 0.0;
    for (size_t i = 0; i < n; i++) {
        x = x * 1664525u + 1013904223u;                 // LCG で [-1, 1) の乱数
        a[i] = (float)(int)x * 0x1p-31f;
        ref += a[i];
    }

    static const struct { const char *name; sum_fn *f; } impls[] = {
        {"scalar", sum_scalar}, {"omp simd", sum_omp},
        {"neon x1", sum_neon1}, {"neon x2", sum_neon2}, {"neon x4", sum_neon4},
        {"neon x8", sum_neon8}, {"neon x16", sum_neon16},
    };
    printf("n = %zu\n", n);
    printf("%-10s %12s %10s %14s\n", "impl", "GFLOP/s", "vs scalar", "rel. error");
    double base = 0.0;
    for (size_t k = 0; k < sizeof impls / sizeof impls[0]; k++) {
        struct job j = {impls[k].f, n, a, 200, 0.0f};
        double t = bench_median(run_job, &j, 5, 21);
        double gflops = (double)n * j.calls / t * 1e-9;
        if (k == 0) base = gflops;
        float s = impls[k].f(n, a);
        printf("%-10s %12.2f %9.2fx %14.3g\n", impls[k].name, gflops, gflops / base,
               fabs((s - ref) / ref));
    }
    free(a);
    return 0;
}
