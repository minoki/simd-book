/* 8.5 SME の外積命令のスループットを、データ型ごと・スレッド数ごとに測る。
 * 比較のため NEON の FMLA も同じ形で測る。メモリには触らないので、演算器の実力だけが見える。
 *
 *   ./sme_ukbench [スレッド数] [反復回数]
 *
 * macOS（Apple M4 など）なら clang -O2 -mcpu=apple-m4 sme_ukbench.c で、
 * Linux なら -march=armv9-a+sme+sme-f64f64 でビルドする。
 * f64 の FMOPA は FEAT_SME_F64F64（オプション）が必要。ACLE はそのとき
 * __ARM_FEATURE_SME_F64F64 を定義すると決めているが、clang 21 は定義しないので、
 * -DWITH_SME_F64 でも有効にできるようにしてある。 */
#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <arm_neon.h>
#include <arm_sme.h>

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static volatile float sink;

/* どの関数も「反復 1 回あたりの積和の回数」を返す。
 * 独立なタイル（f32 なら 4 枚、f64 なら 8 枚）に交互に足し込み、依存を切る */

__arm_locally_streaming __arm_new("za")
static long mopa_f32(long iters)
{
    svbool_t pg = svptrue_b32();
    svfloat32_t x = svdup_f32(1.0f), y = svdup_f32(1e-9f);
    for (long i = 0; i < iters; i++) {
        svmopa_za32_f32_m(0, pg, pg, x, y);
        svmopa_za32_f32_m(1, pg, pg, x, y);
        svmopa_za32_f32_m(2, pg, pg, x, y);
        svmopa_za32_f32_m(3, pg, pg, x, y);
    }
    float out[64];
    svst1_hor_za32(0, 0, pg, out);
    sink = out[0];
    return 4 * (long)(svcntw() * svcntw());
}

#if defined(__ARM_FEATURE_SME_F64F64) || defined(WITH_SME_F64)
__arm_locally_streaming __arm_new("za")
static long mopa_f64(long iters)
{
    svbool_t pg = svptrue_b64();
    svfloat64_t x = svdup_f64(1.0), y = svdup_f64(1e-9);
    for (long i = 0; i < iters; i++) {
        svmopa_za64_f64_m(0, pg, pg, x, y); svmopa_za64_f64_m(1, pg, pg, x, y);
        svmopa_za64_f64_m(2, pg, pg, x, y); svmopa_za64_f64_m(3, pg, pg, x, y);
        svmopa_za64_f64_m(4, pg, pg, x, y); svmopa_za64_f64_m(5, pg, pg, x, y);
        svmopa_za64_f64_m(6, pg, pg, x, y); svmopa_za64_f64_m(7, pg, pg, x, y);
    }
    double out[32];
    svst1_hor_za64(0, 0, pg, out);
    sink = (float)out[0];
    return 8 * (long)(svcntd() * svcntd());
}
#endif

/* f16 → f32 の広げる外積。1 命令で (SVL/32)^2 × 2 回の積和 */
__arm_locally_streaming __arm_new("za")
static long mopa_f16(long iters)
{
    svbool_t pg = svptrue_b16();
    svfloat16_t x = svdup_f16(1.0), y = svdup_f16(0.001);
    for (long i = 0; i < iters; i++) {
        svmopa_za32_f16_m(0, pg, pg, x, y); svmopa_za32_f16_m(1, pg, pg, x, y);
        svmopa_za32_f16_m(2, pg, pg, x, y); svmopa_za32_f16_m(3, pg, pg, x, y);
    }
    float out[64];
    svst1_hor_za32(0, 0, svptrue_b32(), out);
    sink = out[0];
    return 4 * 2 * (long)(svcntw() * svcntw());
}

/* bf16 → f32 */
__arm_locally_streaming __arm_new("za")
static long mopa_bf16(long iters)
{
    svbool_t pg = svptrue_b16();
    svbfloat16_t x = svreinterpret_bf16_u16(svdup_u16(0x3f80));   /* 1.0 */
    svbfloat16_t y = svreinterpret_bf16_u16(svdup_u16(0x3000));
    for (long i = 0; i < iters; i++) {
        svmopa_za32_bf16_m(0, pg, pg, x, y); svmopa_za32_bf16_m(1, pg, pg, x, y);
        svmopa_za32_bf16_m(2, pg, pg, x, y); svmopa_za32_bf16_m(3, pg, pg, x, y);
    }
    float out[64];
    svst1_hor_za32(0, 0, svptrue_b32(), out);
    sink = out[0];
    return 4 * 2 * (long)(svcntw() * svcntw());
}

/* i8 → i32。1 命令で (SVL/32)^2 × 4 回の積和 */
__arm_locally_streaming __arm_new("za")
static long mopa_i8(long iters)
{
    svbool_t pg = svptrue_b8();
    svint8_t x = svdup_s8(1), y = svdup_s8(1);
    for (long i = 0; i < iters; i++) {
        svmopa_za32_s8_m(0, pg, pg, x, y); svmopa_za32_s8_m(1, pg, pg, x, y);
        svmopa_za32_s8_m(2, pg, pg, x, y); svmopa_za32_s8_m(3, pg, pg, x, y);
    }
    int32_t out[64];
    svst1_hor_za32(0, 0, svptrue_b32(), out);
    sink = (float)out[0];
    return 4 * 4 * (long)(svcntw() * svcntw());
}

/* 比較用：NEON の FMLA。独立なアキュムレータ 16 本（第6.4.1節） */
static long neon_f32(long iters)
{
    float32x4_t acc[16];
    for (int j = 0; j < 16; j++) acc[j] = vdupq_n_f32(0.0f);
    float32x4_t x = vdupq_n_f32(1.0f), y = vdupq_n_f32(1e-9f);
    for (long i = 0; i < iters; i++)
        for (int j = 0; j < 16; j++) acc[j] = vfmaq_f32(acc[j], x, y);
    float32x4_t s = acc[0];
    for (int j = 1; j < 16; j++) s = vaddq_f32(s, acc[j]);
    sink = vaddvq_f32(s);
    return 16 * 4;
}

struct job {
    long (*fn)(long);
    long iters, per_iter;
};

static void *worker(void *p)
{
    struct job *j = p;
    j->per_iter = j->fn(j->iters);
    return NULL;
}

/* threads 本のスレッドで同時に fn を走らせ、合計の積和の速さ [G 回/s] を返す */
static double measure(long (*fn)(long), int threads, long iters)
{
    pthread_t th[64];
    struct job jobs[64];
    double t0 = now_sec();
    for (int t = 0; t < threads; t++) {
        jobs[t] = (struct job){ fn, iters, 0 };
        pthread_create(&th[t], NULL, worker, &jobs[t]);
    }
    for (int t = 0; t < threads; t++) pthread_join(th[t], NULL);
    double sec = now_sec() - t0;
    return (double)jobs[0].per_iter * (double)iters * threads / sec * 1e-9;
}

int main(int argc, char **argv)
{
    int threads = argc > 1 ? atoi(argv[1]) : 1;
    /* 2000 万回では 1 回の測定が 10 ms 前後で終わり、クロックが上がりきらないうちに
     * 終わることがあった（M4 Pro で 1 スレッドの FMLA がピークの半分に見えた）。
     * 10 倍に増やし、測る前に同じ処理を一度走らせておく */
    long iters = argc > 2 ? atol(argv[2]) : 200000000;
    if (threads < 1 || threads > 64) threads = 1;
    if (!__arm_has_sme()) {
        printf("# SME is not available on this machine\n");
        return 0;
    }
    printf("# SVL = %zu bits, threads = %d\n", (size_t)svcntsb() * 8, threads);
    measure(neon_f32, threads, iters);       /* ウォームアップ。結果は捨てる */
    printf("op\tG MAC/s\n");
    printf("neon_fmla_f32\t%.1f\n", measure(neon_f32, threads, iters));
    printf("fmopa_f32\t%.1f\n", measure(mopa_f32, threads, iters / 4));
#if defined(__ARM_FEATURE_SME_F64F64) || defined(WITH_SME_F64)
    printf("fmopa_f64\t%.1f\n", measure(mopa_f64, threads, iters / 4));
#endif
    printf("fmopa_f16\t%.1f\n", measure(mopa_f16, threads, iters / 4));
    printf("bfmopa_bf16\t%.1f\n", measure(mopa_bf16, threads, iters / 4));
    printf("smopa_i8\t%.1f\n", measure(mopa_i8, threads, iters / 4));
    return 0;
}
