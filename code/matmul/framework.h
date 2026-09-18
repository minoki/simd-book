/* 外側 5 重ループとパッキング（第5.6節・第5.8節・第5.9節）。
 * 命令セットに依存するのはマイクロカーネルだけで、ここは移植可能な C で書く。 */
#ifndef SIMDBOOK_MATMUL_FRAMEWORK_H
#define SIMDBOOK_MATMUL_FRAMEWORK_H

#include <stddef.h>

// ANCHOR: ukernel
/* マイクロカーネル：c[0:mr][0:nr] += Ap * Bp。
 * ap は mr × kc のパネルで、k を 1 つ進めるごとに mr 要素が連続する。
 * bp は kc × nr のパネルで、k を 1 つ進めるごとに nr 要素が連続する。
 * c の行と行は ldc 要素離れている。端数は呼び出し側が吸収するので、
 * カーネルは常に mr × nr の完全なブロックを扱う。 */
typedef void ukernel_fn(size_t kc, const float *restrict ap,
                        const float *restrict bp,
                        float *restrict c, size_t ldc);

struct ukernel {
    size_t mr, nr;     /* SVE / RVV では nr が実行時に決まる */
    ukernel_fn *fn;
};
// ANCHOR_END: ukernel

/* キャッシュブロッキングの大きさ（第5.5.2節） */
struct blocking {
    size_t mc, kc, nc;
};

/* 既定のブロックサイズ。検証用のドライバが小さな値に差し替えて、
 * 端数の経路をすべて通るようにする */
extern struct blocking matmul_blocking;

void matmul_blis(const struct ukernel *uk,
                 size_t l, size_t m, size_t n,
                 float c[restrict l][n],
                 const float a[restrict l][m],
                 const float b[restrict m][n]);

#endif
