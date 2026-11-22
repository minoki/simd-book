第8章のコード。行列アクセラレータ。

- `amx/matmul_bf16.c`  x86 AMX（AMX-BF16）の 32x32 マイクロカーネル (8.3)。第7章の lowprec の枠組みに乗せる。
  QEMU では動かないので、`-I ../lowprec/emul` の代用品でロジックだけ確かめ、命令は Intel SDE で検証する。
  Linux では arch_prctl(ARCH_REQ_XCOMP_PERM) で許可を求めてから使う。
- `sme/matmul_f32.c`   Arm SME の f32 マイクロカーネル (8.5)。第6章の framework.c に乗せる。
  clang が必要。qemu-aarch64 -cpu max,sme512=on などで検証する。
- `sme/sme_ukbench.c`  SME の外積命令のデータ型ごとのスループットと、スレッド数に対するスケーリング (8.5)。
  macOS（Apple M4 など）で走らせる。

ACE (8.4) は実装ハードウェアが存在しないのでコードを置かない。
SpacemiT IME (8.6) は `../lowprec/rvv_ime.c`（第7.5節）を使う。

タイルはレジスタ番号（コンパイル時定数）で指定するので、番号の割り当ては
プログラマの責任になる（8.2.1 節）。各ファイルの先頭に割り当て表をコメントで書くこと。
