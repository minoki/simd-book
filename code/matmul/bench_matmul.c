/* 行列乗算の検証と計測のドライバ。実装のファイル（scalar.c、neon.c など）と
 * 一緒にリンクして使う。実装のファイルは matmul_impls[] を定義する。
 *
 *   ./bench_matmul              正当性の検証だけ（QEMU ではこれを使う）
 *   ./bench_matmul 256 512 ...  検証の後、l = m = n = N の正方で計測する
 *   ./bench_matmul -f neon 1024 名前に neon を含む実装だけ
 *
 * 出力は TSV（付録 B.4）。 */
#include "../common/bench.h"   /* 先頭で include する（POSIX の機能テストマクロのため） */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../common/aligned.h"
#if !defined(_WIN32)
#include <sys/utsname.h>
#endif
#include "../common/matmul_ref.h"
#include "bench_matmul.h"
#include "framework.h"

#ifndef BUILD_FLAGS
#define BUILD_FLAGS "?"
#endif

static void *xmalloc(size_t bytes)
{
    void *p = alloc_aligned(64, (bytes + 63) / 64 * 64);
    if (!p) {
        perror("alloc_aligned");
        exit(1);
    }
    return p;
}

/* 端数がすべての次元で出るように、ブロックサイズと素な大きさを混ぜる（第5.9節） */
static const size_t check_sizes[][3] = {
    { 1, 1, 1 }, { 7, 13, 5 }, { 33, 17, 65 }, { 67, 131, 45 },
    { 128, 256, 64 }, { 211, 300, 97 },
};

/* 小さい整数の入力でビット単位の完全一致を要求する（第5.2.1節） */
static int check_exact(const struct matmul_impl *im, size_t l, size_t m, size_t n)
{
    float *a = xmalloc(l * m * sizeof(float));
    float *b = xmalloc(m * n * sizeof(float));
    float *c = xmalloc(l * n * sizeof(float));
    float *r = xmalloc(l * n * sizeof(float));
    fill_small_int(l * m, a, 1);
    fill_small_int(m * n, b, 2);
    memset(c, 0xff, l * n * sizeof(float));     /* 初期化忘れを NaN で炙り出す */
    matmul_ref(l, m, n, (float (*)[n])r, (const float (*)[m])a, (const float (*)[n])b);
    im->fn(l, m, n, (float (*)[n])c, (const float (*)[m])a, (const float (*)[n])b);
    int ok = exactly_equal(l * n, c, r);
    free_aligned(a); free_aligned(b); free_aligned(c); free_aligned(r);
    return ok;
}

static int check_all(const struct matmul_impl *im)
{
    const struct blocking saved = matmul_blocking;
    /* 既定のブロックサイズと、端数の経路を細かく通すための小さなブロックサイズの 2 通り */
    const struct blocking tiny = { .mc = 20, .kc = 23, .nc = 40 };
    int ok = 1;
    for (int t = 0; t < 2; t++) {
        matmul_blocking = t == 0 ? saved : tiny;
        for (size_t s = 0; s < sizeof check_sizes / sizeof check_sizes[0]; s++) {
            size_t l = check_sizes[s][0], m = check_sizes[s][1], n = check_sizes[s][2];
            if (!check_exact(im, l, m, n)) {
                printf("# FAIL %s: l=%zu m=%zu n=%zu (blocking %s)\n",
                       im->name, l, m, n, t == 0 ? "default" : "tiny");
                ok = 0;
            }
        }
    }
    matmul_blocking = saved;
    return ok;
}

struct run_arg {
    const struct matmul_impl *im;
    size_t n;
    int inner;           /* 1 回の計測の中で何回呼ぶか（小さい n 用） */
    float *a, *b, *c;
};

static void run(void *p)
{
    struct run_arg *r = p;
    size_t n = r->n;
    for (int i = 0; i < r->inner; i++) {
        r->im->fn(n, n, n, (float (*)[n])r->c, (const float (*)[n])r->a, (const float (*)[n])r->b);
        do_not_optimize(r->c);
    }
}

static void measure(const struct matmul_impl *im, size_t n)
{
    float *a = xmalloc(n * n * sizeof(float));
    float *b = xmalloc(n * n * sizeof(float));
    float *c = xmalloc(n * n * sizeof(float));
    float *r = xmalloc(n * n * sizeof(float));
    fill_random(n * n, a, 3);
    fill_random(n * n, b, 4);
    struct run_arg arg = { im, n, 1, a, b, c };

    /* 1 回走らせて所要時間の見当をつける。1 回の計測が 1 ミリ秒に満たなければ
     * 内側で繰り返し、合計 1 秒ほどになる回数を測る */
    double t0 = now_sec();
    run(&arg);
    t0 = now_sec() - t0;
    if (t0 < 1e-3) {
        arg.inner = (int)(1e-3 / (t0 > 1e-7 ? t0 : 1e-7)) + 1;
        t0 *= arg.inner;
    }
    int rep = t0 > 0.0 ? (int)(1.0 / t0) : 30;
    rep = rep < 3 ? 3 : rep > 30 ? 30 : rep;
    double sec = bench_median(run, &arg, 1, rep) / arg.inner;

    /* 実数入力での誤差。参照実装は遅いので n が大きいときは省く */
    double err = -1.0;
    if (n <= 1024) {
        matmul_ref(n, n, n, (float (*)[n])r, (const float (*)[n])a, (const float (*)[n])b);
        err = max_relative_error(n * n, c, r);
    }
    printf("%zu\t%s\t%.2f\t%.2e\n", n, im->name, gemm_gflops(n, sec), err);
    fflush(stdout);
    free_aligned(a); free_aligned(b); free_aligned(c); free_aligned(r);
}

int main(int argc, char **argv)
{
    const char *filter = NULL;
    int argi = 1;
    if (argi + 1 < argc && strcmp(argv[argi], "-f") == 0) {
        filter = argv[argi + 1];
        argi += 2;
    }

    /* ブロックサイズは環境変数 MATMUL_MC / MATMUL_KC / MATMUL_NC で変えられる */
    const char *e;
    if ((e = getenv("MATMUL_MC"))) matmul_blocking.mc = strtoul(e, NULL, 10);
    if ((e = getenv("MATMUL_KC"))) matmul_blocking.kc = strtoul(e, NULL, 10);
    if ((e = getenv("MATMUL_NC"))) matmul_blocking.nc = strtoul(e, NULL, 10);

#if defined(_WIN32)
    /* Windows には uname がないので、OS 名とビルド時のアーキテクチャだけを書く */
#if defined(__x86_64__) || defined(_M_X64)
    printf("# Windows x86_64\n");
#elif defined(__aarch64__) || defined(_M_ARM64)
    printf("# Windows aarch64\n");
#else
    printf("# Windows\n");
#endif
#else
    struct utsname u;
    uname(&u);
    printf("# %s %s %s\n", u.sysname, u.release, u.machine);
#endif
    printf("# compiler: %s\n", __VERSION__);
    printf("# flags: %s\n", BUILD_FLAGS);
    printf("# blocking: mc=%zu kc=%zu nc=%zu\n",
           matmul_blocking.mc, matmul_blocking.kc, matmul_blocking.nc);
    matmul_describe();

    int ok = 1;
    for (size_t i = 0; i < matmul_n_impls; i++) {
        const struct matmul_impl *im = &matmul_impls[i];
        if (filter && !strstr(im->name, filter)) {
            continue;
        }
        int r = check_all(im);
        printf("# check %-24s %s\n", im->name, r ? "OK" : "FAIL");
        ok &= r;
    }
    if (!ok) {
        return 1;
    }

    if (argi < argc) {
        printf("n\timpl\tGFLOP/s\trel.err\n");
    }
    for (int s = argi; s < argc; s++) {
        size_t n = strtoul(argv[s], NULL, 10);
        for (size_t i = 0; i < matmul_n_impls; i++) {
            if (filter && !strstr(matmul_impls[i].name, filter)) {
                continue;
            }
            measure(&matmul_impls[i], n);
        }
    }
    return 0;
}
