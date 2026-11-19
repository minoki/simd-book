/* 6.4 実験 1：マイクロカーネル単体の計測。パネルを L1 に置いたまま同じカーネルを
 * 繰り返し呼び、アキュムレータの本数とスループットの関係を見る（第4.7.4節と同じ趣旨）。
 * メモリの影響を除くため、kc = 256 のパネル（合計 16KiB 以下）を使い回す */
#include "../common/bench.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../common/aligned.h"
#include "../common/matmul_ref.h"
#include "neon_kernels.h"

enum { KC = 256, REP = 20000 };

struct arg {
    const struct neon_ukernel *uk;
    const float *ap, *bp;
    float *c;
};

static void run(void *p)
{
    struct arg *x = p;
    for (int r = 0; r < REP; r++) {
        /* 前回の呼び出しの結果に依存させる。そうしないと、アウトオブオーダー実行で
         * 前後の呼び出しの依存チェーンが重なり、レイテンシが見えなくなる */
        float z = x->c[0];
        __asm__ volatile("" : "+w"(z));
        size_t off = z != z;      /* 常に 0 だが、コンパイラには分からない */
        x->uk->fn(KC, x->ap + off, x->bp, x->c, x->uk->nr);
    }
}

/* パッキング済みのパネルに対するカーネルの結果を、素朴な計算と比べる */
static int check(const struct neon_ukernel *uk, const float *ap, const float *bp)
{
    size_t mr = uk->mr, nr = uk->nr;
    float c[8 * 16] = { 0 }, ref[8 * 16] = { 0 };
    uk->fn(KC, ap, bp, c, nr);
    for (size_t p = 0; p < KC; p++)
        for (size_t i = 0; i < mr; i++)
            for (size_t j = 0; j < nr; j++)
                ref[i * nr + j] += ap[p * mr + i] * bp[p * nr + j];
    return exactly_equal(mr * nr, c, ref);
}

int main(void)
{
    float *ap = alloc_aligned(64, (8 * KC + 16) * sizeof(float));
    float *bp = alloc_aligned(64, (16 * KC + 16) * sizeof(float));
    float c[8 * 16];
    fill_small_int(8 * KC + 16, ap, 1);
    fill_small_int(16 * KC + 16, bp, 2);

    printf("kernel\taccumulators\tGFLOP/s\n");
    for (size_t i = 0; i < neon_n_ukernels; i++) {
        const struct neon_ukernel *uk = &neon_ukernels[i];
        if (!check(uk, ap, bp)) {
            printf("# FAIL %s\n", uk->name);
            return 1;
        }
        memset(c, 0, sizeof c);
        struct arg x = { uk, ap, bp, c };
        double sec = bench_median(run, &x, 2, 15);
        double flops = 2.0 * (double)(uk->mr * uk->nr) * KC * REP;
        printf("%s\t%zu\t%.1f\n", uk->name, uk->mr * uk->nr / 4, flops / sec * 1e-9);
    }
    return 0;
}
