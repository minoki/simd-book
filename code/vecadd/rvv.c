/* 4.5 RISC-V Vector の intrinsics */
#include <stddef.h>
#include <riscv_vector.h>
#include "check.h"

// ANCHOR: vecadd
void vecadd(size_t n, float c[restrict n], const float a[restrict n], const float b[restrict n])
{
    for (size_t i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);          // 今回処理する要素数
        vfloat32m1_t va = __riscv_vle32_v_f32m1(a + i, vl);
        vfloat32m1_t vb = __riscv_vle32_v_f32m1(b + i, vl);
        __riscv_vse32_v_f32m1(c + i, __riscv_vfadd_vv_f32m1(va, vb, vl), vl);
        i += vl;
    }
}
// ANCHOR_END: vecadd

// ANCHOR: m4
/* m1 を m4 に書き換えただけ。1 命令で 4 本分のレジスタを扱う */
void vecadd_m4(size_t n, float c[restrict n], const float a[restrict n], const float b[restrict n])
{
    for (size_t i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m4(n - i);
        vfloat32m4_t va = __riscv_vle32_v_f32m4(a + i, vl);
        vfloat32m4_t vb = __riscv_vle32_v_f32m4(b + i, vl);
        __riscv_vse32_v_f32m4(c + i, __riscv_vfadd_vv_f32m4(va, vb, vl), vl);
        i += vl;
    }
}
// ANCHOR_END: m4

int main(void)
{
    printf("VLMAX (e32, m1) = %zu, (e32, m4) = %zu\n",
           __riscv_vsetvlmax_e32m1(), __riscv_vsetvlmax_e32m4());
    return check_vecadd("rvv m1", vecadd) | check_vecadd("rvv m4", vecadd_m4);
}
