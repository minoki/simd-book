# 付録D: 参考文献

> [骨子]執筆時に参照した資料。URLは執筆時点のもの。

## D.1 命令セットのマニュアル

- Intel® 64 and IA-32 Architectures Software Developer's Manual
- Intel® Intrinsics Guide：<https://www.intel.com/content/www/us/en/docs/intrinsics-guide/>
- Intel® Architecture Instruction Set Extensions and Future Features Programming Reference（AMX, AVX10等）
- AMD64 Architecture Programmer's Manual
- Arm Architecture Reference Manual for A-profile architecture
- Arm C Language Extensions（ACLE）：<https://arm-software.github.io/acle/>
- Arm Neon Intrinsics Reference / Arm SVE, SME Intrinsics Reference
- RISC-V "V" Vector Extension Specification：<https://github.com/riscvarchive/riscv-v-spec>
- RISC-V Vector Intrinsic Specification：<https://github.com/riscv-non-isa/rvv-intrinsic-doc>
- SpacemiT IME（Integrated Matrix Extension）のドキュメント：<https://github.com/spacemit-com/docs-ai>（第7.5節、第8.6節）
- The AI Compute Extensions (ACE) for x86, x86 Ecosystem Advisory Group Whitepaper：<https://x86ecosystem.org/>（第8.4節）

## D.2 行列乗算

- Goto, K. and van de Geijn, R. "Anatomy of High-Performance Matrix Multiplication", ACM TOMS, 2008.
- Van Zee, F. and van de Geijn, R. "BLIS: A Framework for Rapidly Instantiating BLAS Functionality", ACM TOMS, 2015.
- BLISのソースと `kernels/` 以下の各アーキテクチャ向けマイクロカーネル：<https://github.com/flame/blis>
- OpenBLAS：<https://github.com/OpenMathLib/OpenBLAS>
- Williams, S. et al. "Roofline: An Insightful Visual Performance Model for Multicore Architectures", CACM, 2009.（第1.5節）

## D.3 SME

- Zenn: 「Arm's Scalable Matrix Extension（SME）を試す」（著者）：<https://zenn.dev/mod_poppo/articles/arm-scalable-matrix-extension>
- "Hello SME! Generating Fast Matrix Multiplication Kernels Using the Scalable Matrix Extension"：arXiv:2409.18779
- Apple M4のSMEに関する調査：<https://github.com/tzakharko/m4-sme-exploration>

## D.4 GPU

- OpenCL Specification / Vulkan Specification / WebGPU Specification / WGSL Specification
- Metal Shading Language Specification
- "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance"等のGEMM最適化解説（第10.1〜10.3節の段階分けの参考）

## D.5 著者の関連記事

本書と内容が重なる部分は、以下の記事に詳しい。

- 「SIMD命令比較」：<https://zenn.dev/mod_poppo/articles/simd-comparison>（第2章、第3章）
- 「AVX10とは何だったのか」：<https://blog.miz-ar.info/2026/08/avx10/>（第3.1節。2025年3月の方針変更の経緯）
- 「x86-64機械語入門AVX/AVX-512編」：<https://zenn.dev/mod_poppo/articles/x86-64-vex-evex>（第3.1節、本書では踏み込まないエンコーディングの話）
- 「RISC-Vベクトル拡張（Vector, RVV）メモ」：<https://zenn.dev/mod_poppo/scraps/c04489c3759e20>（第3.3節、第4.5節）
- 「自動ベクトル化とC言語のrestrict」：<https://zenn.dev/mod_poppo/articles/vectorization-and-restrict>（第4.1節）
- 「Arm32のSIMD（NEON）と非正規化数」：<https://zenn.dev/mod_poppo/articles/arm32-neon-subnormal>（第4.1節のコラム）
- 「CPUの機能を実行時に検出する：x86編」：<https://zenn.dev/mod_poppo/articles/detect-processor-features-x86>（第4.8節）
- 「CPUの機能を実行時に検出する：実践編」：<https://zenn.dev/mod_poppo/articles/using-processor-features>（第4.8節。function multiversioningもこちら）
- 「AVX10.2の新機能」：<https://zenn.dev/mod_poppo/articles/new-features-of-avx10-2>（第3.1節）
- 「Arm's Scalable Matrix Extension（SME）を試す」（第8.5節）
- 「x86 APXは関数の呼び出し規約をどう変えるか」：<https://blog.miz-ar.info/2026/07/x86-apx-calling-convention/>（第8.2.4節。レジスタを増やすとABIがどうなるかという話）

## D.6 プログラミング言語まわり（第11章）

- Rustのfloat algebraic operations（`f32::algebraic_add` など）：標準ライブラリのドキュメントと安定化のトラッキングissue（第11.2節）
- `std::intrinsics` のfast系演算（第11.2節。algebraic系との違いに注意）
- Rustのエイリアス規則とLLVMの `noalias`（第11.3節）
- ISO C: `restrict` の規定（N3220 6.7.4）（第11.3節）
- Zigの `comptime`：<https://ziglang.org/documentation/master/#comptime>（第11.7節）
- P1045R1 "constexpr Function Parameters"（第11.7節）
- ISPC：<https://ispc.github.io/>（第11.9節）
- Halide：<https://halide-lang.org/>（第11.9節。計算とスケジュールの分離）
- Juliaの `@simd` と `@fastmath`（第11.2節。許可の粒度がループと式に分かれている例）
- Zigの `inline for`（第11.8節。comptimeによる確実なループ展開）
- P1306 "Expansion statements"（C++26の `template for`）（第11.8節）
- Futhark：<https://futhark-lang.org/>（コラム「関数型言語の理念は生きるか」）
- Accelerate（Haskellの配列計算ライブラリ）（同コラム）

## D.7 ツール

- godbolt.org（Compiler Explorer）：生成コードの確認に
- QEMU：<https://www.qemu.org/>
- uiCA / llvm-mca：命令スケジューリングの静的解析
- Intel® Software Development Emulator（SDE）：手持ちの実機にないx86拡張の検証（付録A.4）
