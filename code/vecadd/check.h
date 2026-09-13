/* ベクトル加算の実装を参照実装と照合する。第4章の各ファイルから使う。 */
#ifndef VECADD_CHECK_H
#define VECADD_CHECK_H

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

typedef void vecadd_fn(size_t n, float c[restrict n],
                       const float a[restrict n], const float b[restrict n]);

/* 割り切れない長さを含めて何通りかの n で照合する。
 * 出力配列の直後に番兵を置き、範囲外への書き込みも検出する。 */
static int check_vecadd(const char *name, vecadd_fn *f)
{
    static const size_t sizes[] = {0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 100, 1000, 1001};
    const size_t guard = 8;
    int bad = 0;
    for (size_t t = 0; t < sizeof sizes / sizeof sizes[0]; t++) {
        size_t n = sizes[t];
        float *a = malloc((n + guard) * sizeof(float));
        float *b = malloc((n + guard) * sizeof(float));
        float *c = malloc((n + guard) * sizeof(float));
        for (size_t i = 0; i < n + guard; i++) {
            a[i] = (float)i * 0.5f;
            b[i] = 1000.0f - (float)i;
            c[i] = -1.0f;
        }
        f(n, c, a, b);
        for (size_t i = 0; i < n; i++) {
            if (c[i] != a[i] + b[i]) {
                printf("%s: n=%zu, c[%zu] = %g (expected %g)\n", name, n, i, c[i], a[i] + b[i]);
                bad = 1;
                break;
            }
        }
        for (size_t i = n; i < n + guard; i++) {
            if (c[i] != -1.0f) {
                printf("%s: n=%zu, c[%zu] was overwritten\n", name, n, i);
                bad = 1;
                break;
            }
        }
        free(a); free(b); free(c);
    }
    printf("%-12s %s\n", name, bad ? "NG" : "OK");
    return bad;
}

#endif
