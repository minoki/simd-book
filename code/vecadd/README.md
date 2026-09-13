第4章のコード。シグネチャは可変長修飾型でサイズを先頭に置く:

```c
void vecadd(size_t n, float c[restrict n], const float a[restrict n], const float b[restrict n]);
float sum(size_t n, const float a[n]);
```

- `check.h` ：ベクトル加算の照合ハーネス（各ファイルの `main` から使う）
- `plain.c` ：plain C と自動ベクトル化。`restrict` あり／なし (4.1)
- `x86.c`   ：SSE / AVX / AVX-512 intrinsics。関数ごとの `target` 属性で命令セットを指定 (4.2)
- `neon.c`  ：NEON intrinsics (4.3)
- `sve.c`   ：SVE intrinsics。`svcntw()` を印字する (4.4)
- `rvv.c`   ：RVV intrinsics。LMUL=1 と LMUL=4 の 2 通り、VLMAX を印字する (4.5)
- `gnuvec.c`：GNU ベクトル拡張。16 バイトと 64 バイトの型 (4.6)
- `sum.c`   ：総和 (reduction)。アキュムレータ本数 1/2/4/8/16 を書き分けて計測する (4.7)
- `hsum.c`  ：最後の水平加算を ISA ごとに書いたもの。1 ファイルで AVX / NEON / SVE / RVV に対応 (4.7.5)

ビルドと実行は `../Makefile` の `check-native` / `check-x86` / `check-arm` / `check-riscv`。
