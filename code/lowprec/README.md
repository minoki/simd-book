第7章のコード。低精度・行列命令。

- `lowprec.h` / `framework_lp.c`：パッキング（k 方向に G 個ずつまとめる）と外側のループ (7.2)。
  VNNI 用の符号なし化の補正もここ (7.3)
- `bench_lowprec.h` / `bench_lowprec.c`：検証と計測のドライバ。整数の実装は int8 の全域の入力で、
  bf16 の実装は小さい整数の入力で、ビット単位の一致を要求する。計測時は量子化込みの誤差も出す (7.4)
- `x86_bf16.c`   AVX-512 BF16（VDPBF16PS）14x32 (7.2)
- `x86_vnni.c`   AVX-512 VNNI（VPDPBUSD）14x32 (7.3)
- `x86_impls.c`  x86 の実装の一覧。第6.3節の f32 版も並べる
- `neon_dot.c`   SDOT 8x12 (7.4)
- `neon_mmla.c`  SMMLA 8x8 / 8x12 (7.4)
- `neon_bf16.c`  BFDOT 8x12 / BFMMLA 8x8 (7.4)
- `neon_impls.c` Arm の実装の一覧。第6.4節の f32 版も並べる
- `rvv_ime.c`    SpacemiT IME（smt.vmadot）16x32。K3 の A100 コア専用 (7.5)。
  `-DIME_SIMULATE` で仕様書の疑似コードによるモックに差し替える
- `emul/immintrin.h`：検証専用。x86 の実機も SDE もない環境で、x86 のカーネルのロジック
  （パッキング、添字、補正）を確かめるための代用品。`-I lowprec/emul` でネイティブにビルドする

Arm のコードは clang でビルドする（gcc はアキュムレータの配列をレジスタに置き切れない）。
