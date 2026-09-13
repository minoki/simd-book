/* 4.4 SVE の intrinsics */
#include <stddef.h>
#include <stdint.h>
#include <arm_sve.h>
#include "check.h"

// ANCHOR: vecadd
void vecadd(size_t n, float c[restrict n], const float a[restrict n], const float b[restrict n])
{
    for (size_t i = 0; i < n; i += svcntw()) {
        svbool_t pg = svwhilelt_b32((uint64_t)i, (uint64_t)n);
        svfloat32_t va = svld1_f32(pg, a + i);
        svfloat32_t vb = svld1_f32(pg, b + i);
        svst1_f32(pg, c + i, svadd_f32_x(pg, va, vb));
    }
}
// ANCHOR_END: vecadd

int main(void)
{
    printf("svcntw() = %llu (vector length = %llu bits)\n",
           (unsigned long long)svcntw(), (unsigned long long)svcntb() * 8);
    return check_vecadd("sve", vecadd);
}
