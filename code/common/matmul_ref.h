#ifndef SIMDBOOK_MATMUL_REF_H
#define SIMDBOOK_MATMUL_REF_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* 参照実装。C = A * B。すべて f32・row-major。
   A は l x m、B は m x n、C は l x n (第5.2節)。
   可変長修飾型を使い、サイズパラメータを先頭に置く (第5.1.3節)。 */
void matmul_ref(size_t l, size_t m, size_t n,
                float c[restrict l][n],
                const float a[restrict l][m],
                const float b[restrict m][n]);

/* 検証用の入力を作る (第5.2.1節、付録 B.7)。
   fill_small_int: [-8,8] の整数。丸め誤差が出ないのでビット単位で一致するはず。
   fill_random:    [-1,1] の一様乱数。相対誤差で判定する。 */
void fill_small_int(size_t count, float p[count], uint32_t seed);
void fill_random(size_t count, float p[count], uint32_t seed);

/* 完全一致の検査。fill_small_int の入力に対してはこれが通るべき。 */
bool exactly_equal(size_t count, const float got[count], const float ref[count]);

/* 誤差の最大値を、参照値の最大絶対値で正規化したもの。tolerance との比較は呼び出し側で行う。
   要素ごとの相対誤差にしないのは、打ち消しで 0 に近くなった要素の相対誤差が
   意味を持たないため (第5.2.1節)。 */
double max_relative_error(size_t count, const float got[count], const float ref[count]);

#endif
