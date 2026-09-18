第5〜6章のコード。

- `layout_demo.c`：row-major の確認。多次元配列の要素のアドレスを印字する (5.1.2)
- `vmt_demo.c`   ：可変長修飾型と手書きのアドレス計算の生成コードを比べる (5.1.3)。`-S` で見る
- `check_demo.c` ：整数入力の完全一致と実数入力の正規化誤差を、累算順序の違う実装で試す (5.2.1)
- `framework.h` / `framework.c`：外側 5 重ループとパッキング。ISA 非依存 (5.6, 5.8, 6.3)。
  `-fopenmp` を付けると ic ループをスレッドで分ける (5.10, 6.4.5)
- `bench_matmul.h` / `bench_matmul.c`：検証と計測のドライバ。実装のファイルとリンクする。
  引数なしなら検証だけ、`N ...` を渡すと正方で計測する。`-f 名前` で実装を絞る。
  ブロックサイズは環境変数 `MATMUL_MC` / `MATMUL_KC` / `MATMUL_NC` で変えられる
- `scalar.c`     ：スカラー基準実装 (6.1)
- `autovec.c`    ：plain C の段階的最適化 (6.2)
- `x86_avx2.c` / `x86_avx512.c`：x86 マイクロカーネル (6.3)
- `neon.c`       ：NEON マイクロカーネル (6.4)。8x8、8x12、プリフェッチ付き、パッキングなし
- `neon_kernels.h` / `neon_ukbench.c`：カーネル単体の計測。アキュムレータの本数の実験 (6.4.1)
- `openblas.c`   ：比較用に cblas_sgemm を共通シグネチャで包んだもの (6.4.6)
- `sve.c`        ：SVE マイクロカーネル (6.5)
- `rvv.c`        ：RVV マイクロカーネル (6.6)

共通シグネチャ（可変長修飾型、サイズ先頭。5.1.3）:

```c
void matmul_xxx(size_t l, size_t m, size_t n,
                float c[restrict l][n],
                const float a[restrict l][m],
                const float b[restrict m][n]);
```

マイクロカーネルはパッキング済みの連続バッファを扱うので、そこだけ素の `float *` を使う。
