共通コード。

- `bench.h` / `bench.c` ：計測ハーネス（付録 B）
- `matmul_ref.h` / `matmul_ref.c`：参照実装・乱数生成・誤差評価（第5.2節、付録 B.7）

全実装は次の共通シグネチャを持つ（可変長修飾型、サイズは先頭。第6.1.3節）。
サイズは一般の l x m, m x n を扱う:

```c
void matmul_xxx(size_t l, size_t m, size_t n,
                float c[restrict l][n],
                const float a[restrict l][m],
                const float b[restrict m][n]);
```

正当性の検証は 2 種類の入力で行う（第6.2.1節）。小さい整数の入力では
ビット単位の完全一致を要求し、乱数の入力では相対誤差で判定する。

外側 5 重ループとパッキング（第6.6節・第6.8節）は `../matmul/framework.c` に 1 つだけ置き、
マイクロカーネルだけを ISA ごとに差し替える。
