/* 第7章の検証と計測のドライバ。実装のファイル（neon_dot.c など）と一緒にリンクする。
 *
 *   ./bench_lowprec              正当性の検証だけ
 *   ./bench_lowprec 512 1024     検証の後、l = m = n = N の正方で計測する
 *   ./bench_lowprec -f mmla 1024 名前に mmla を含む実装だけ
 *
 * 性能は、整数の実装なら GOPS（積和を 2 演算と数える）、それ以外は GFLOP/s。
 * 誤差は [-1, 1) の乱数を入力にして、f32 の参照実装との差を第5.2.1節の方法で測る。
 * 整数の実装には、入力を 127 倍して int8 に丸めたもの（量子化）を渡す。 */
#include "../common/bench.h"   /* 先頭で include する（POSIX の機能テストマクロのため） */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../common/aligned.h"
#include "../common/matmul_ref.h"
#include "bench_lowprec.h"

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

static void matmul_ref_i8(size_t l, size_t m, size_t n, int32_t c[l][n],
                          const int8_t a[l][m], const int8_t b[m][n])
{
    for (size_t i = 0; i < l; i++)
        for (size_t j = 0; j < n; j++) {
            int32_t s = 0;
            for (size_t k = 0; k < m; k++) s += a[i][k] * b[k][j];
            c[i][j] = s;
        }
}

static void fill_i8(size_t count, int8_t p[count], uint32_t seed)
{
    uint32_t s = seed;
    for (size_t i = 0; i < count; i++) {
        s = s * 1664525u + 1013904223u;
        p[i] = (int8_t)(s >> 24);       /* [-128, 127] の全域 */
    }
}

/* 実装を呼ぶ。入力と出力は種類に応じて読み替える */
static void call(const struct lp_impl *im, size_t l, size_t m, size_t n,
                 void *c, const void *a, const void *b)
{
    if (im->kind == LP_KIND_I8)
        lp_matmul_i8(im->k, l, m, n, c, a, b);
    else if (im->kind == LP_KIND_BF16)
        lp_matmul_bf16(im->k, l, m, n, c, a, b);
    else
        im->f32(l, m, n, c, a, b);
}

/* 端数がすべての次元で出るように、ブロックサイズと素な大きさを混ぜる */
static const size_t check_sizes[][3] = {
    { 1, 1, 1 }, { 7, 13, 5 }, { 33, 17, 65 }, { 67, 131, 45 }, { 211, 300, 97 },
};

static int check(const struct lp_impl *im)
{
    int ok = 1;
    for (size_t s = 0; s < sizeof check_sizes / sizeof check_sizes[0]; s++) {
        size_t l = check_sizes[s][0], m = check_sizes[s][1], n = check_sizes[s][2];
        int32_t *c = xmalloc(l * n * 4), *r = xmalloc(l * n * 4);
        void *a, *b;
        if (im->kind == LP_KIND_I8) {
            /* 整数：int8 の全域を入力にして、int32 の結果の完全一致を要求する */
            a = xmalloc(l * m); b = xmalloc(m * n);
            fill_i8(l * m, a, 1); fill_i8(m * n, b, 2);
            matmul_ref_i8(l, m, n, (int32_t (*)[n])r, a, b);
        } else {
            /* 浮動小数点数：小さい整数は bf16 でも正確に表せるので、やはり完全一致を要求する */
            a = xmalloc(l * m * 4); b = xmalloc(m * n * 4);
            fill_small_int(l * m, a, 1); fill_small_int(m * n, b, 2);
            matmul_ref(l, m, n, (float (*)[n])r, a, b);
        }
        memset(c, 0xff, l * n * 4);
        call(im, l, m, n, c, a, b);
        if (memcmp(c, r, l * n * 4) != 0) {
            printf("# FAIL %s: l=%zu m=%zu n=%zu\n", im->name, l, m, n);
            ok = 0;
        }
        free_aligned(a); free_aligned(b); free_aligned(c); free_aligned(r);
    }
    return ok;
}

struct run_arg {
    const struct lp_impl *im;
    size_t n;
    void *a, *b, *c;
};

static void run(void *p)
{
    struct run_arg *r = p;
    call(r->im, r->n, r->n, r->n, r->c, r->a, r->b);
    do_not_optimize(r->c);
}

// ANCHOR: quantize
/* [-1, 1) の実数を int8 に量子化する。スケールは 127 に固定（全要素で共通） */
static void quantize(size_t count, int8_t q[count], const float x[count])
{
    for (size_t i = 0; i < count; i++)
        q[i] = (int8_t)lrintf(x[i] * 127.0f);
}
// ANCHOR_END: quantize

static void measure(const struct lp_impl *im, size_t n)
{
    float *af = xmalloc(n * n * 4), *bf = xmalloc(n * n * 4);
    float *ref = xmalloc(n * n * 4), *got = xmalloc(n * n * 4);
    int8_t *aq = xmalloc(n * n), *bq = xmalloc(n * n);
    void *c = xmalloc(n * n * 4);
    fill_random(n * n, af, 3);
    fill_random(n * n, bf, 4);
    quantize(n * n, aq, af);
    quantize(n * n, bq, bf);

    int is_i8 = im->kind == LP_KIND_I8;
    struct run_arg arg = { im, n, is_i8 ? (void *)aq : af, is_i8 ? (void *)bq : bf, c };
    double t0 = now_sec();
    run(&arg);
    t0 = now_sec() - t0;
    int rep = t0 > 0.0 ? (int)(1.0 / t0) : 30;
    rep = rep < 3 ? 3 : rep > 30 ? 30 : rep;
    double sec = bench_median(run, &arg, 1, rep);

    double err = -1.0;
    if (n <= 1024) {
        matmul_ref(n, n, n, (float (*)[n])ref, (const float (*)[n])af, (const float (*)[n])bf);
        if (is_i8) {            /* int32 の結果を実数に戻す */
            for (size_t i = 0; i < n * n; i++)
                got[i] = (float)((int32_t *)c)[i] / (127.0f * 127.0f);
        } else {
            memcpy(got, c, n * n * 4);
        }
        err = max_relative_error(n * n, got, ref);
    }
    printf("%zu\t%s\t%.1f\t%s\t%.2e\n", n, im->name, gemm_gflops(n, sec),
           is_i8 ? "GOPS" : "GFLOP/s", err);
    fflush(stdout);
    free_aligned(af); free_aligned(bf); free_aligned(ref); free_aligned(got);
    free_aligned(aq); free_aligned(bq); free_aligned(c);
}

int main(int argc, char **argv)
{
    const char *filter = NULL;
    int argi = 1;
    if (argi + 1 < argc && strcmp(argv[argi], "-f") == 0) {
        filter = argv[argi + 1];
        argi += 2;
    }
    printf("# compiler: %s\n", __VERSION__);
    printf("# flags: %s\n", BUILD_FLAGS);
    lp_describe();

    int ok = 1;
    for (size_t i = 0; i < lp_n_impls; i++) {
        if (filter && !strstr(lp_impls[i].name, filter)) continue;
        int r = check(&lp_impls[i]);
        printf("# check %-24s %s\n", lp_impls[i].name, r ? "OK" : "FAIL");
        ok &= r;
    }
    if (!ok) return 1;

    if (argi < argc) printf("n\timpl\tperf\tunit\trel.err\n");
    for (int s = argi; s < argc; s++) {
        size_t n = strtoul(argv[s], NULL, 10);
        for (size_t i = 0; i < lp_n_impls; i++) {
            if (filter && !strstr(lp_impls[i].name, filter)) continue;
            measure(&lp_impls[i], n);
        }
    }
    return 0;
}
