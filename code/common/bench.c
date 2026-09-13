/* 計測ハーネスの実装。付録 B を参照。 */
#include "bench.h"
#include <stdlib.h>

int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

double bench_median(void (*f)(void *), void *arg, int warmup, int rep)
{
    for (int i = 0; i < warmup; i++) {
        f(arg);
    }
    double *t = malloc((size_t)rep * sizeof *t);
    for (int i = 0; i < rep; i++) {
        double t0 = now_sec();
        f(arg);
        t[i] = now_sec() - t0;
    }
    qsort(t, (size_t)rep, sizeof *t, cmp_double);
    double m = t[rep / 2];
    free(t);
    return m;
}
