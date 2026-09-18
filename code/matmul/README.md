第5〜6章のコード。

- `layout_demo.c`：row-major の確認。多次元配列の要素のアドレスを印字する (5.1.2)
- `vmt_demo.c`   ：可変長修飾型と手書きのアドレス計算の生成コードを比べる (5.1.3)。`-S` で見る
- `check_demo.c` ：整数入力の完全一致と実数入力の正規化誤差を、累算順序の違う実装で試す (5.2.1)
- `framework.c`  ：外側 5 重ループとパッキング。ISA 非依存 (5.6, 5.8)
- `scalar.c`     ：スカラー基準実装 (6.1)
- `autovec.c`    ：plain C の段階的最適化 (6.2)
- `x86_avx2.c` / `x86_avx512.c`：x86 マイクロカーネル (6.3)
- `neon.c`       ：NEON マイクロカーネル (6.4)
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
