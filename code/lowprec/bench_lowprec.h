/* 第7章の検証・計測ドライバ（bench_lowprec.c）と各実装のファイルの間の約束 */
#ifndef SIMDBOOK_BENCH_LOWPREC_H
#define SIMDBOOK_BENCH_LOWPREC_H

#include "../matmul/bench_matmul.h"   /* matmul_fn（第6章の共通シグネチャ） */
#include "lowprec.h"

enum lp_kind {
    LP_KIND_I8,     /* int8 の入力、int32 の出力。lp_matmul_i8 で呼ぶ */
    LP_KIND_BF16,   /* f32 の入力を bf16 に丸める。lp_matmul_bf16 で呼ぶ */
    LP_KIND_F32,    /* 比較用の f32 の実装（第6章）。f32 を直接呼ぶ */
};

struct lp_impl {
    const char *name;
    enum lp_kind kind;
    const struct lp_kernel *k;
    matmul_fn *f32;
};

extern const struct lp_impl lp_impls[];
extern const size_t lp_n_impls;
void lp_describe(void);

#define LP_IMPLS(...)                                               \
    const struct lp_impl lp_impls[] = { __VA_ARGS__ };             \
    const size_t lp_n_impls = sizeof lp_impls / sizeof lp_impls[0]

#endif
