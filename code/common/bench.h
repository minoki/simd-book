/* 共通のベンチマークハーネス。付録 B の方針に対応する。 */
#ifndef SIMDBOOK_BENCH_H
#define SIMDBOOK_BENCH_H

/* clock_gettime は POSIX なので、-std=c17 でも見えるようにする。
 * このヘッダは <time.h> より先に include すること。 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <stddef.h>
#include <stdint.h>
#include <time.h>

#if defined(_WIN32)
/* MinGW（MSYS2）の clock_gettime は winpthreads にあるので、Windows の API を直接使う */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

static inline double now_sec(void)
{
    LARGE_INTEGER freq, t;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)freq.QuadPart;
}
#else
static inline double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

/* 最適化による消去を防ぐ (付録 B.3) */
static inline void do_not_optimize(void *p)
{
    __asm__ volatile("" : : "r"(p) : "memory");
}

/* 中央値を採るための比較関数 */
int cmp_double(const void *a, const void *b);

/* 実行時間の中央値 [s] を返す。warmup 回捨ててから rep 回測る。 */
double bench_median(void (*f)(void *), void *arg, int warmup, int rep);

/* 行列乗算の性能 [GFLOP/s] */
static inline double gemm_gflops(size_t n, double sec)
{
    return 2.0 * (double)n * (double)n * (double)n / sec * 1e-9;
}

#endif
