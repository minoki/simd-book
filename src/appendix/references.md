# 付録 D: 参考文献

> [骨子] 執筆時に参照した資料。URL は執筆時点のもの。

## D.1 命令セットのマニュアル

- Intel® 64 and IA-32 Architectures Software Developer's Manual
- Intel® Intrinsics Guide：<https://www.intel.com/content/www/us/en/docs/intrinsics-guide/>
- Intel® Architecture Instruction Set Extensions and Future Features Programming Reference（AMX, AVX10 等）
- AMD64 Architecture Programmer's Manual
- Arm Architecture Reference Manual for A-profile architecture
- Arm C Language Extensions (ACLE)：<https://arm-software.github.io/acle/>
- Arm Neon Intrinsics Reference / Arm SVE, SME Intrinsics Reference
- RISC-V "V" Vector Extension Specification：<https://github.com/riscvarchive/riscv-v-spec>
- RISC-V Vector Intrinsic Specification：<https://github.com/riscv-non-isa/rvv-intrinsic-doc>
- SpacemiT IME (Integrated Matrix Extension) のドキュメント：<https://github.com/spacemit-com/docs-ai>（第7.5節、第8.6節）
- The AI Compute Extensions (ACE) for x86, x86 Ecosystem Advisory Group Whitepaper：<https://x86ecosystem.org/>（第8.4節）

## D.2 行列乗算

- Goto, K. and van de Geijn, R. "Anatomy of High-Performance Matrix Multiplication", ACM TOMS, 2008.
- Van Zee, F. and van de Geijn, R. "BLIS: A Framework for Rapidly Instantiating BLAS Functionality", ACM TOMS, 2015.
- BLIS のソースと `kernels/` 以下の各アーキテクチャ向けマイクロカーネル：<https://github.com/flame/blis>
- OpenBLAS：<https://github.com/OpenMathLib/OpenBLAS>
- Williams, S. et al. "Roofline: An Insightful Visual Performance Model for Multicore Architectures", CACM, 2009.（第1.5節）

## D.3 SME

- Zenn: 「Arm's Scalable Matrix Extension (SME) を試す」（著者）：<https://zenn.dev/mod_poppo/articles/arm-scalable-matrix-extension>
- "Hello SME! Generating Fast Matrix Multiplication Kernels Using the Scalable Matrix Extension"：arXiv:2409.18779
- Apple M4 の SME に関する調査：<https://github.com/tzakharko/m4-sme-exploration>

## D.4 GPU

- OpenCL Specification / Vulkan Specification / WebGPU Specification / WGSL Specification
- Metal Shading Language Specification
- "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance" 等の GEMM 最適化解説（第9.1〜9.3節の段階分けの参考）

## D.5 著者の関連記事

本書と内容が重なる部分は、以下の記事に詳しい。

- 「SIMD命令比較」：<https://zenn.dev/mod_poppo/articles/simd-comparison>（第2章）
- 「AVX10とは何だったのか」：<https://blog.miz-ar.info/2026/08/avx10/>（第2.4節。2025年3月の方針変更の経緯）
- 「x86-64機械語入門 AVX/AVX-512編」：<https://zenn.dev/mod_poppo/articles/x86-64-vex-evex>（第2.4節、本書では踏み込まないエンコーディングの話）
- 「RISC-V ベクトル拡張（Vector, RVV）メモ」：<https://zenn.dev/mod_poppo/scraps/c04489c3759e20>（第2.6節、第3.5節）
- 「Arm32のSIMD (NEON) と非正規化数」：<https://zenn.dev/mod_poppo/articles/arm32-neon-subnormal>（第3.1節のコラム）
- 「CPUの機能を実行時に検出する：x86編」：<https://zenn.dev/mod_poppo/articles/detect-processor-features-x86>（第3.8節）
- 「CPUの機能を実行時に検出する：実践編」：<https://zenn.dev/mod_poppo/articles/using-processor-features>（第3.8節。function multiversioning もこちら）
- 「AVX10.2の新機能」：<https://zenn.dev/mod_poppo/articles/new-features-of-avx10-2>（第2.4節）
- 「Arm's Scalable Matrix Extension (SME) を試す」（第8.5節）

## D.6 ツール

- godbolt.org (Compiler Explorer)：生成コードの確認に
- QEMU：<https://www.qemu.org/>
- uiCA / llvm-mca：命令スケジューリングの静的解析
- Intel® Software Development Emulator (SDE)：手持ちの実機にない x86 拡張の検証（付録 A.4）
