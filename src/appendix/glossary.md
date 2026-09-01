# 付録 C: 用語対応表

> [骨子] 本文中に散らばった対応表をここに集約する。読者が読み返す先。

## C.1 GPU の実行モデル

本書は Vulkan / WebGPU の用語を基準とする（第4.2節）。

| 本書 (Vulkan/WebGPU) | CUDA | OpenCL | Metal |
| --- | --- | --- | --- |
| invocation | thread | work-item | thread |
| subgroup | warp | sub-group | SIMD-group |
| workgroup | thread block | work-group | threadgroup |
| dispatch | grid (kernel launch) | NDRange | grid |
| workgroup shared memory | shared memory | local memory | threadgroup memory |
| private memory | local memory / registers | private memory | thread memory |
| storage buffer | global memory | global memory | device buffer |
| uniform buffer | constant memory | constant memory | constant buffer |
| barrier | `__syncthreads()` | `barrier()` | `threadgroup_barrier()` |
| compute shader | kernel | kernel | kernel |
| `local_size` | `blockDim` | local work size | threads per threadgroup |
| 行列ユニット | Tensor Core (`wmma`) | なし | `simdgroup_matrix` |

注意: OpenCL の "local memory" は workgroup 共有メモリ、CUDA の "local memory" は invocation 私有のスピル領域であり、意味が逆。

## C.2 SIMD の用語

| 概念 | x86 | Arm NEON | Arm SVE | RISC-V V |
| --- | --- | --- | --- | --- |
| ベクトルレジスタ | XMM/YMM/ZMM | V0–V31 | Z0–Z31 | v0–v31 |
| マスク | k0–k7 (AVX-512) | (比較結果 + BSL) | P0–P15 | v0 |
| ベクトル幅 | 128/256/512 | 128 | 実装依存 | 実装依存 (VLEN) |
| 幅の取得 | コンパイル時定数 | コンパイル時定数 | `svcntw()` 等 | `vsetvl` の戻り値 |
| ヘッダ | `<immintrin.h>` | `<arm_neon.h>` | `<arm_sve.h>` | `<riscv_vector.h>` |
| 命名の例 | `_mm256_add_ps` | `vaddq_f32` | `svadd_f32_x` | `__riscv_vfadd_vv_f32m1` |

## C.3 行列演算命令

| | 入力 → 累算 | 1 命令の積和数 (128bit 換算) |
| --- | --- | --- |
| `FMLA` / `VFMADD*PS` | f32 → f32 | 4 |
| `BFDOT` / `VDPBF16PS` | bf16 → f32 | 8 |
| `SDOT` / `VPDPBUSD` | i8 → i32 | 16 |
| `BFMMLA` | bf16 → f32 | 16 |
| `SMMLA` | i8 → i32 | 32 |
| `FMOPA` (SME, SVL=512) | f32 → f32 | 256 |
| `smt.vmadot` (SpacemiT IME) | i8 → i32 | 実装依存 |
| `TDPBF16PS` (AMX) | bf16 → f32 | 8192 (1 命令全体) |

## C.4 日本語表記の対応

| 本書の表記 | 英語 |
| --- | --- |
| レーン | lane |
| 行優先 / 列優先 | row-major / column-major |
| 可変長修飾型 | variably modified type |
| 総和 / リダクション | reduction |
| 結合法則 | associativity |
| ベクトル長非依存 | vector length agnostic (VLA) |
| 述語 / マスク | predicate / mask |
| 空間方向 / 時間方向 | （対応する英語なし。本書独自の整理、第1章） |
| 構造体の配列 / 配列の構造体 | AoS / SoA |
| プレディケート | predicate |
| サイズ不定の型 | sizeless type |
| 可変長修飾型 | variably modified type |
| 集約 / 分散 | gather / scatter |
| 演算強度 | arithmetic intensity |
| マイクロカーネル | micro-kernel |
| パッキング | packing |
| ブロッキング / タイリング | blocking / tiling |
| アキュムレータ多重化 | accumulator unrolling |
| ストリーミングモード | streaming mode (SME) |
| タイル / スライス | tile / slice (SME, AMX) |
| 占有率 | occupancy |
