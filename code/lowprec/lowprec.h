/* 第7章の共通部分。低精度の行列乗算のパッキングと、外側のループ。
 *
 * 第6章の framework.c と同じく「マイクロカーネルだけを差し替える」構造だが、
 * 入力の型とパッキングのレイアウトが命令ごとに違うので、それをカーネルの記述に持たせる。 */
#ifndef SIMDBOOK_LOWPREC_H
#define SIMDBOOK_LOWPREC_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

// ANCHOR: bf16
/* f32 → bf16。上位 16bit を取り出し、切り捨てた下位 16bit で最近接偶数に丸める。
 * NaN は扱わない（本書の入力には現れない） */
static inline uint16_t f32_to_bf16(float x)
{
    uint32_t u;
    memcpy(&u, &x, sizeof u);
    u += 0x7fff + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}

static inline float bf16_to_f32(uint16_t h)
{
    uint32_t u = (uint32_t)h << 16;
    float x;
    memcpy(&x, &u, sizeof x);
    return x;
}
// ANCHOR_END: bf16

// ANCHOR: kernel
/* パッキング済みのパネルの中で、要素をどう並べるか。
 * 行（A）または列（B）ごとに、k 方向の G 個をひとまとまりにして並べる。
 * つまりパネル内の (行 i, k) の要素は ((k / G) * mr + i) * G + k % G 番目に置く。
 * G = 1 なら第6章のパッキングと同じ。命令が「k 方向の何個を 1 レーンに詰めるか」で G が決まる */
enum lp_type {
    LP_I8,      /* int8 のまま */
    LP_U8,      /* int8 に 128 を足して uint8 にする（x86 VNNI 用） */
    LP_BF16,    /* f32 を bf16 に丸める */
};

/* マイクロカーネル：c[0:mr][0:nr] = Ap * Bp（上書き）。kp は G の倍数に切り上げた k の長さ。
 * c の要素は int32_t（整数の入力）か float（bf16 の入力）。 */
typedef void lp_kernel_fn(size_t kp, const void *restrict ap,
                          const void *restrict bp, void *restrict c, size_t ldc);

struct lp_kernel {
    size_t mr, nr, g;
    enum lp_type type_a, type_b;
    lp_kernel_fn *fn;
    size_t g_b;     /* B だけ G を変えるとき（第8.3節の AMX）。0 なら g と同じ */
};
// ANCHOR_END: kernel

/* 整数の入力。C = A * B を int32 で正確に求める */
void lp_matmul_i8(const struct lp_kernel *k, size_t l, size_t m, size_t n,
                  int32_t c[restrict l][n],
                  const int8_t a[restrict l][m],
                  const int8_t b[restrict m][n]);

/* f32 の入力を bf16 に丸めて掛け、f32 で累算する */
void lp_matmul_bf16(const struct lp_kernel *k, size_t l, size_t m, size_t n,
                    float c[restrict l][n],
                    const float a[restrict l][m],
                    const float b[restrict m][n]);

#endif
