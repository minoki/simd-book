/* 第7章の外側のループとパッキング。
 * 第6.4.2節で見た通り、M4 Pro ではキャッシュブロッキングの効果が小さかったので、
 * ここでは行列全体を一度にパッキングし、k 方向も分割しない（kc = m）。 */
#include "lowprec.h"
#include <stdlib.h>
#include "../common/aligned.h"

static size_t round_up(size_t x, size_t r) { return (x + r - 1) / r * r; }

static size_t esize(enum lp_type t) { return t == LP_BF16 ? 2 : 1; }

/* 入力の要素 src[s] を読んで、パネルに置く形に変換する。
 * 入力は LP_I8 と LP_U8 なら int8、LP_BF16 なら f32 */
static void put(enum lp_type t, void *dst, size_t idx,
                const void *src, size_t s, int valid)
{
    switch (t) {
    case LP_I8:
        ((int8_t *)dst)[idx] = valid ? ((const int8_t *)src)[s] : 0;
        break;
    case LP_U8:     /* 128 を足して符号なしにする。はみ出しは「0 + 128」で埋める */
        ((uint8_t *)dst)[idx] = (uint8_t)((valid ? ((const int8_t *)src)[s] : 0) + 128);
        break;
    case LP_BF16:
        ((uint16_t *)dst)[idx] = valid ? f32_to_bf16(((const float *)src)[s]) : 0;
        break;
    }
}

// ANCHOR: pack
/* rows 行 × kk 列の行列（要素 (i, k) は src[i * si + k * sk]）を、
 * r 行ずつのパネルに詰める。パネルの中は k 方向に g 個ずつまとめる */
static void *pack(enum lp_type t, const void *src, size_t rows, size_t kk, size_t si, size_t sk,
                  size_t r, size_t g, size_t kp)
{
    size_t npanel = (rows + r - 1) / r;
    void *dst = alloc_aligned(64, round_up(npanel * r * kp * esize(t) + 64, 64));
    size_t idx = 0;
    for (size_t p = 0; p < npanel; p++)
        for (size_t k0 = 0; k0 < kp; k0 += g)          /* k の g 個組ごとに */
            for (size_t i = p * r; i < p * r + r; i++)  /* パネルの r 行それぞれの */
                for (size_t k = k0; k < k0 + g; k++)    /* g 個を連続に並べる */
                    put(t, dst, idx++, src, i * si + k * sk,
                        i < rows && k < kk);
    return dst;
}
// ANCHOR_END: pack

static void run(const struct lp_kernel *kn, size_t l, size_t m, size_t n,
                void *c, const void *a, const void *b)
{
    const size_t mr = kn->mr, nr = kn->nr, g_b = kn->g_b ? kn->g_b : kn->g;
    const size_t kp = round_up(round_up(m, kn->g), g_b);
    /* A は (i, k) → a[i * m + k]、B は列 j を「行」とみなして (j, k) → b[k * n + j] */
    void *ap = pack(kn->type_a, a, l, m, m, 1, mr, kn->g, kp);
    void *bp = pack(kn->type_b, b, n, m, 1, n, nr, g_b, kp);
    int32_t *tmp = malloc(mr * nr * sizeof *tmp);   /* 端のブロック用。int32 と float は同じ大きさ */

    for (size_t j = 0; j < n; j += nr) {
        const char *bpan = (const char *)bp + j * kp * esize(kn->type_b);
        for (size_t i = 0; i < l; i += mr) {
            const char *apan = (const char *)ap + i * kp * esize(kn->type_a);
            int32_t *cb = (int32_t *)c + i * n + j;
            if (i + mr <= l && j + nr <= n) {
                kn->fn(kp, apan, bpan, cb, n);
            } else {                        /* 端数：一時バッファに出して有効な部分だけ写す */
                kn->fn(kp, apan, bpan, tmp, nr);
                for (size_t ii = 0; ii < mr && i + ii < l; ii++)
                    for (size_t jj = 0; jj < nr && j + jj < n; jj++)
                        cb[ii * n + jj] = tmp[ii * nr + jj];
            }
        }
    }
    free_aligned(ap);
    free_aligned(bp);
    free(tmp);
}

// ANCHOR: correction
void lp_matmul_i8(const struct lp_kernel *k, size_t l, size_t m, size_t n,
                  int32_t c[restrict l][n],
                  const int8_t a[restrict l][m],
                  const int8_t b[restrict m][n])
{
    run(k, l, m, n, c, a, b);
    /* B に 128 を足して符号なしにした場合、結果には 128 * Σ_k a[i][k] が余分に乗っている */
    if (k->type_b == LP_U8) {
        for (size_t i = 0; i < l; i++) {
            int32_t s = 0;
            for (size_t p = 0; p < m; p++) s += a[i][p];
            for (size_t j = 0; j < n; j++) c[i][j] -= 128 * s;
        }
    }
}
// ANCHOR_END: correction

void lp_matmul_bf16(const struct lp_kernel *k, size_t l, size_t m, size_t n,
                    float c[restrict l][n],
                    const float a[restrict l][m],
                    const float b[restrict m][n])
{
    run(k, l, m, n, c, a, b);
}
