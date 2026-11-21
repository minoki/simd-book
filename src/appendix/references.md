# 付録D：参考文献

執筆のときに参照した資料をまとめます。URLは執筆時点（2026年9月）のものです。括弧の中は、主に参照した本文の節です。

## D.1 命令セットのマニュアルと仕様

- Intel® 64 and IA-32 Architectures Software Developer's Manual（本書ではOrder Number 325462-092を参照）。`VPDPBUSD`、`VDPBF16PS`、`VCVTNE2PS2BF16`、`TDPBF16PS`の疑似コードは第7章と第8章で引用しました。
- Intel® Advanced Vector Extensions 10.2 Architecture Specification（361050-007）（第3.1.4節、第7.3節）
- Intel® Architecture Instruction Set Extensions and Future Features Programming Reference（AMX、AVX10など）
- Intel® Intrinsics Guide：<https://www.intel.com/content/www/us/en/docs/intrinsics-guide/>
- AMD64 Architecture Programmer's Manual
- Arm Architecture Reference Manual for A-profile architecture（DDI 0487 M.d）。A64の命令の記述（XML版）も参照しました。non-temporalなロードの順序付けの例外（第2.4節のコラム）
- Arm C Language Extensions（ACLE）：<https://arm-software.github.io/acle/>。SMEの関数属性とlazy savingの扱いは第8.2.4節、第8.5節で参照しました。
- Arm Neon Intrinsics Reference／Arm SVE、SME Intrinsics Reference
- Procedure Call Standard for the Arm 64-bit Architecture（AAPCS64）。ZAのlazy savingの規定（第8.2.4節）
- System V Application Binary Interface, AMD64 Architecture Processor Supplement（x86-64 psABI）：<https://gitlab.com/x86-psABIs/x86-64-ABI>。`tmm0`〜`tmm7`と`tilecfg`が関数呼び出しをまたいで保存されないことの規定（第8.2.4節）
- RISC-V "V" Vector Extension Specification：<https://github.com/riscvarchive/riscv-v-spec>
- RISC-V Vector Intrinsic Specification：<https://github.com/riscv-non-isa/rvv-intrinsic-doc>
- SpacemiT AI Matrix Extension Instruction Set（`Zvvm_spacemit` Profile, Version 0.6）：<https://github.com/spacemit-com/docs-ai>。`smt.vmadot`の意味とエンコーディング（第7.5節、第8.6節）
- The AI Compute Extensions (ACE) for x86, x86 Ecosystem Advisory Group Whitepaper, Version 1.0（2026年4月15日）：<https://x86ecosystem.org/wp-content/uploads/2026/03/ACE-Whitepaper-v1.pdf>（第8.4節）
- ACE v2 / AVX10.3 Architecture Specification, x86 Ecosystem Advisory Group, Version 0.9.2.4（2026年11月）：<https://x86ecosystem.org/wp-content/uploads/2026/11/ACE_v2_AVX10_3_Specification_public.pdf>（第3.1.4節、第8.4節）
- OCP Microscaling Formats (MX) Specification Version 1.0：<https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf>（第8.4節）

## D.2 行列乗算

- Goto, K. and van de Geijn, R. "Anatomy of High-Performance Matrix Multiplication", ACM TOMS, 2008.（第5章）
- Van Zee, F. and van de Geijn, R. "BLIS: A Framework for Rapidly Instantiating BLAS Functionality", ACM TOMS, 2015.（第5.6節）
- BLISのソースと、`kernels/`以下の各アーキテクチャ向けのマイクロカーネル：<https://github.com/flame/blis>（第6章）
- OpenBLAS：<https://github.com/OpenMathLib/OpenBLAS>（第6.4.6節の比較）
- Williams, S. et al. "Roofline: An Insightful Visual Performance Model for Multicore Architectures", CACM, 2009.（第1.5節）

## D.3 SME

- Zenn：「ArmのScalable Matrix Extension (SME)を試す」（筆者）：<https://zenn.dev/mod_poppo/articles/arm-scalable-matrix-extension>。M4のSVLが512bitであること（第8.5節）
- "Hello SME! Generating Fast Matrix Multiplication Kernels Using the Scalable Matrix Extension"：arXiv:2409.18779
- Apple M4のSMEに関する調査：<https://github.com/tzakharko/m4-sme-exploration>。特に「A brief overview of SME in Apple M4」と「Outer Product Microbenchmarks」の2つの報告。演算ユニットがクラスタごとに1つであること、データ型ごとの性能、ZAへの直接のロードが遅いこと（第8.5節）

## D.4 GPU

- OpenCL Specification／Vulkan Specification（`VK_KHR_cooperative_matrix`を含む）／WebGPU Specification／WGSL Specification
- Metal Shading Language Specification（`simdgroup_matrix`、第10.6節）
- Chrome for Developers, "What's New in WebGPU"：<https://developer.chrome.com/docs/web-platform/webgpu/news>。`subgroups`や`shader-f16`の提供状況（第9.6.1節）
- wgpuとnaga：<https://github.com/gfx-rs/wgpu>。WGSLの検証と、MSLへの変換の例（第9.6.1節）
- Deno（WebGPUの実装）：<https://deno.com/>（第10.5節の検証）
- Mesaのlavapipe（ソフトウェアによるVulkanの実装）、Khronosの検証レイヤ（Vulkan Validation Layers）（第10.7節の検証）
- PoCL（Portable Computing Language）：<https://portablecl.org/>（第10.4節の検証）
- "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance"などのGEMMの最適化の解説（第10.1節から第10.3節の段階分けの参考）

## D.5 筆者の関連記事

本書と内容が重なるところは、以下の記事に詳しく書いています。

- 「SIMD命令比較」：<https://zenn.dev/mod_poppo/articles/simd-comparison>（第2章、第3章）
- 「AVX10とは何だったのか」：<https://blog.miz-ar.info/2026/08/avx10/>（第3.1節。2025年3月の方針変更の経緯）
- 「x86-64機械語入門AVX/AVX-512編」：<https://zenn.dev/mod_poppo/articles/x86-64-vex-evex>（第3.1節。本書では踏み込まないエンコーディングの話）
- 「RISC-Vベクトル拡張（Vector, RVV）メモ」：<https://zenn.dev/mod_poppo/scraps/c04489c3759e20>（第3.3節、第4.5節）
- 「自動ベクトル化とC言語のrestrict」：<https://zenn.dev/mod_poppo/articles/vectorization-and-restrict>（第4.1節）
- 「Arm32のSIMD（NEON）と非正規化数」：<https://zenn.dev/mod_poppo/articles/arm32-neon-subnormal>（第4.1節のコラム）
- 「CPUの機能を実行時に検出する：x86編」：<https://zenn.dev/mod_poppo/articles/detect-processor-features-x86>（第4.8節）
- 「CPUの機能を実行時に検出する：実践編」：<https://zenn.dev/mod_poppo/articles/using-processor-features>（第4.8節。function multiversioningもこちら）
- 「AVX10.2の新機能」：<https://zenn.dev/mod_poppo/articles/new-features-of-avx10-2>（第3.1節）
- 「ArmのScalable Matrix Extension (SME)を試す」：<https://zenn.dev/mod_poppo/articles/arm-scalable-matrix-extension>（D.3節、第8.5節）
- 「x86 APXは関数の呼び出し規約をどう変えるか」：<https://blog.miz-ar.info/2026/07/x86-apx-calling-convention/>（第8.2.4節。レジスタを増やすとABIがどうなるかという話）

## D.6 プログラミング言語まわり（第11章）

- Rustの浮動小数点数の代数的な演算（`f32::algebraic_add`など）：標準ライブラリの文書と、安定化のトラッキングissue <https://github.com/rust-lang/rust/issues/136469>（第11.2節。Rust 1.98で安定化）
- Rustの`std::intrinsics`のfast系の演算（第11.2節。algebraic系との違いに注意）
- Rustの参照のエイリアスの規則と、LLVMの`noalias`（第11.3節）
- Rustの`#[target_feature]`（安全な関数への付与、第11.4節）
- Struct target features RFC：<https://github.com/rust-lang/rfcs/pull/3525>（第11.4節。機能の証拠となる型の値を持ち回る提案）
- ISO/IEC TS 18661-5（浮動小数点数の最適化を制御するpragma。第4.7.2節、第11.2節）
- ISO C：`restrict`の規定（N3220の6.7.4）（第11.3節）
- Juliaの`@simd`と`@fastmath`（第11.2節。許可の粒度がループと式に分かれている例）
- Zigの`comptime`と`inline for`：<https://ziglang.org/documentation/master/#comptime>（第11.7節、第11.8節）
- P1045R1 "constexpr Function Parameters"（第11.7節）
- P1306 "Expansion statements"（C++26の`template for`）（第11.8節）
- ISPC：<https://ispc.github.io/>（第11.9節、第11.10節）
- Halide：<https://halide-lang.org/>（第11.10節。計算とスケジュールの分離）
- Zigの`std.MultiArrayList`：<https://github.com/ziglang/zig/blob/master/lib/std/multi_array_list.zig>（第11.9節）
- P2996 "Reflection for C++26"：<https://wg21.link/P2996>（第11.9節。構造体からSoAの型を作る例）
- StructArrays.jl：<https://github.com/JuliaArrays/StructArrays.jl>（第11.9節）
- Sandy Maguire "Higher-Kinded Data"：<https://reasonablypolymorphic.com/blog/higher-kinded-data/>（第11.9節）
- barbies（HaskellのHKDのライブラリ）：<https://hackage.haskell.org/package/barbies>（第11.9節）
- Futhark：<https://futhark-lang.org/>（コラム「関数型言語の理念は生きるか」）
- Accelerate（Haskellの配列計算のライブラリ）（同コラム）

## D.7 ツール

- Compiler Explorer（godbolt.org）：生成コードの確認に
- QEMU：<https://www.qemu.org/>（付録A.5）
- Intel® Software Development Emulator（SDE）：手元の実機にないx86の拡張の検証（付録A.4）
- uiCA、llvm-mca：命令のスケジューリングの静的な解析
- mdBook：<https://rust-lang.github.io/mdBook/>（本書の生成）
