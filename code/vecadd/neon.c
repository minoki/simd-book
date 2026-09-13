/* 4.3 Arm NEON の intrinsics */
#include <stddef.h>
#include <arm_neon.h>
#include "check.h"

// ANCHOR: vecadd
void vecadd(size_t n, float c[restrict n], const float a[restrict n], const float b[restrict n])
{
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t va = vld1q_f32(a + i);
        float32x4_t vb = vld1q_f32(b + i);
        vst1q_f32(c + i, vaddq_f32(va, vb));
    }
    for (; i < n; i++) {           // 剰余はスカラーで（マスクがない）
        c[i] = a[i] + b[i];
    }
}
// ANCHOR_END: vecadd

int main(void)
{
    return check_vecadd("neon", vecadd);
}
