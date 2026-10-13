/* 参照実装と検証用の道具。第5.2節、付録 B.7 */
#include "matmul_ref.h"
#include <math.h>
#include <string.h>

// ANCHOR: ref
void matmul_ref(size_t l, size_t m, size_t n,
                float c[restrict l][n],
                const float a[restrict l][m],
                const float b[restrict m][n])
{
    for (size_t i = 0; i < l; i++) {
        for (size_t j = 0; j < n; j++) {
            float acc = 0.0f;
            for (size_t k = 0; k < m; k++) {
                acc += a[i][k] * b[k][j];
            }
            c[i][j] = acc;
        }
    }
}
// ANCHOR_END: ref

/* 線形合同法。乱数の質は問わない。再現できればよい */
static uint32_t next_u32(uint32_t *state)
{
    *state = *state * 1664525u + 1013904223u;
    return *state;
}

// ANCHOR: fill
void fill_small_int(size_t count, float p[count], uint32_t seed)
{
    uint32_t s = seed;
    for (size_t i = 0; i < count; i++) {
        p[i] = (float)((int)(next_u32(&s) >> 28) - 8);   // [-8, 7] の整数
    }
}

void fill_random(size_t count, float p[count], uint32_t seed)
{
    uint32_t s = seed;
    for (size_t i = 0; i < count; i++) {
        p[i] = (float)(int32_t)next_u32(&s) * 0x1p-31f;  // [-1, 1) の一様乱数
    }
}
// ANCHOR_END: fill

// ANCHOR: compare
bool exactly_equal(size_t count, const float got[count], const float ref[count])
{
    return memcmp(got, ref, count * sizeof(float)) == 0;
}

double max_relative_error(size_t count, const float got[count], const float ref[count])
{
    double worst = 0.0, scale = 0.0;
    for (size_t i = 0; i < count; i++) {
        double e = fabs((double)got[i] - (double)ref[i]);
        if (e > worst) {
            worst = e;
        }
        if (fabs((double)ref[i]) > scale) {
            scale = fabs((double)ref[i]);
        }
    }
    return scale > 0.0 ? worst / scale : worst;
}
// ANCHOR_END: compare
