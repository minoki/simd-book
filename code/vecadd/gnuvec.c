/* 4.6 GNU ベクトル拡張。gcc / clang 共通で、どのターゲットでもビルドできる */
#include <stddef.h>
#include <string.h>
#include "check.h"

// ANCHOR: vecadd
typedef float f32x4 __attribute__((vector_size(16)));   // float × 4 = 16 バイト

void vecadd(size_t n, float c[restrict n], const float a[restrict n], const float b[restrict n])
{
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        f32x4 va, vb;
        memcpy(&va, a + i, sizeof va);     // アラインメントを仮定しないロード
        memcpy(&vb, b + i, sizeof vb);
        f32x4 vc = va + vb;                // 演算子がそのまま使える
        memcpy(c + i, &vc, sizeof vc);
    }
    for (; i < n; i++) {
        c[i] = a[i] + b[i];
    }
}
// ANCHOR_END: vecadd

// ANCHOR: wide
typedef float f32x16 __attribute__((vector_size(64)));  // 512 bit。128 bit の機械では 4 命令に分割される

void vecadd_wide(size_t n, float c[restrict n], const float a[restrict n], const float b[restrict n])
{
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        f32x16 va, vb;
        memcpy(&va, a + i, sizeof va);
        memcpy(&vb, b + i, sizeof vb);
        f32x16 vc = va + vb;
        memcpy(c + i, &vc, sizeof vc);
    }
    for (; i < n; i++) {
        c[i] = a[i] + b[i];
    }
}
// ANCHOR_END: wide

int main(void)
{
    return check_vecadd("gnuvec", vecadd) | check_vecadd("gnuvec wide", vecadd_wide);
}
