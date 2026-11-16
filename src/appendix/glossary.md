# 付録C: 用語対応表

本文に出てきた対応表を、ここにまとめます。

## C.1 GPUの実行モデル

本書は、Vulkan／WebGPUの用語を基準にしています（第9.3節）。

| 本書（Vulkan／WebGPU） | CUDA | OpenCL | Metal |
| --- | --- | --- | --- |
| invocation | thread | work-item | thread |
| subgroup | warp（32） | sub-group | SIMD-group（32） |
| workgroup | thread block | work-group | threadgroup |
| dispatch | grid | NDRange | grid |
| workgroup共有メモリ | shared memory | local memory | threadgroup memory |
| privateなメモリ | registers／local memory | private memory | thread memory |
| storage buffer | global memory | global memory | device buffer |
| uniform buffer | constant memory | constant memory | constant buffer |
| barrier | `__syncthreads()` | `barrier()` | `threadgroup_barrier()` |
| compute shader | kernel | kernel | kernel |
| `workgroup_size`（GLSLでは`local_size`） | `blockDim` | local work size | threads per threadgroup |
| 自分の番号（`global_invocation_id`） | `blockIdx * blockDim + threadIdx` | `get_global_id()` | `thread_position_in_grid` |
| 行列演算ユニット | Tensor Core（`wmma`など） | なし | `simdgroup_matrix` |

Vulkanの行列演算ユニットは`VK_KHR_cooperative_matrix`（GLSLの`coopmat`型）、WebGPUではsubgroup matrixとして実験的な段階にあります（第9.6.1節、第10.7節）。

**注意**：OpenCLの「local memory」はworkgroup共有メモリのことですが、CUDAの「local memory」はinvocation専用の（レジスタに収まらなかった変数を置く）メモリのことで、ほぼ逆の意味です。「thread」も、CUDAとMetalではinvocationのことで、CPUのスレッドとは粒度がまったく違います。

## C.2 SIMDの用語

| 概念 | x86 | Arm NEON | Arm SVE | RISC-V V |
| --- | --- | --- | --- | --- |
| ベクトルレジスタ | XMM／YMM／ZMM | V0〜V31 | Z0〜Z31 | v0〜v31 |
| マスク | k0〜k7（AVX-512） | なし（比較の結果と`BSL`で選ぶ） | P0〜P15 | v0 |
| ベクトルの幅 | 128／256／512bit | 128bit | 実装依存（128〜2048bit） | 実装依存（VLEN） |
| 幅の取得 | コンパイル時の定数 | コンパイル時の定数 | `svcntw()`など | `vsetvl`の戻り値 |
| ヘッダ | `<immintrin.h>` | `<arm_neon.h>` | `<arm_sve.h>` | `<riscv_vector.h>` |
| 名前の例 | `_mm256_add_ps` | `vaddq_f32` | `svadd_f32_x` | `__riscv_vfadd_vv_f32m1` |
| レーン指定の積和 | なし（ブロードキャストしてから積和） | `vfmaq_laneq_f32` | `svmla_lane_f32`（128bitのセグメントごと） | `vfmacc_vf`（スカラーを直接渡す） |

SMEのストリーミングモードでは、ベクトルの幅はSVL（Streaming Vector Length）で、通常のSVEの幅とは別です。M4ではSVLが512bitです（第8.5節）。

## C.3 行列演算の命令

1命令あたりの積和の回数を、128bitあたりに換算したものと、1命令全体のものの両方で示します（第7.6節、第8.1節）。

| 命令 | 入力 → 累算 | 積和（128bitあたり） | 積和（1命令全体） |
| --- | --- | --- | --- |
| `FMLA`（NEON） | `f32` → `f32` | 4 | 4 |
| `VFMADD231PS`（AVX-512） | `f32` → `f32` | 4 | 16 |
| `BFDOT`（NEON） | `bf16` → `f32` | 8 | 8 |
| `VDPBF16PS`（AVX-512） | `bf16` → `f32` | 8 | 32 |
| `SDOT`（NEON） | `i8` → `i32` | 16 | 16 |
| `VPDPBUSD`（AVX-512） | `u8 × i8` → `i32` | 16 | 64 |
| `BFMMLA`（NEON） | `bf16` → `f32` | 16 | 16 |
| `SMMLA`（NEON） | `i8` → `i32` | 32 | 32 |
| `FMOPA`（SME、SVL=512） | `f32` → `f32` | 64 | 256 |
| `SMOPA`（SME、SVL=512） | `i8` → `i32` | 256 | 1024 |
| ACEの外積（`i8`） | `i8` → `i32` | 256 | 1024 |
| `TOP8FMXBF4PS`（ACE v2） | MX FP4 → `f32` | 512 | 2048 |
| `TOP1PS`（ACE v2、オプション） | `f32` → `f32` | 64 | 256 |
| `smt.vmadot`（SpacemiT IME、A100） | `i8` → `i32` | 128 | 1024 |
| `TDPBF16PS`（AMX） | `bf16` → `f32` | 換算しない | 8192 |
| `TDPBSSD`（AMX） | `i8` → `i32` | 換算しない | 16384 |

「128bitあたり」は、入力のベクトルレジスタ1本の幅で割ったものです。SME、ACE、IMEのようにタイルに累算する命令は、入力の大きさに対して積和の回数が多いので、この換算でも非常に大きな値になります。AMXは入力そのものがタイルなので、この換算はしません。

M4のNEONで実測した、毎サイクルの積和の回数は第7.4節の表7-5にあります。1命令あたりの積和の回数が多くても、実際に速いとは限りません。

## C.4 日本語の表記の対応

| 本書の表記 | 英語 |
| --- | --- |
| 空間方向／時間方向 | （対応する英語はない。本書独自の整理、第1章） |
| レーン | lane |
| 端数 | remainder |
| 行優先／列優先 | row-major／column-major |
| 可変長修飾型 | variably modified type |
| 総和、リダクション | reduction |
| 結合法則 | associativity |
| アキュムレータの分割 | multiple accumulators |
| ベクトル長非依存 | vector length agnostic（VLA） |
| プレディケート、マスク | predicate、mask |
| サイズ不定の型 | sizeless type |
| 構造体の配列／配列の構造体 | AoS／SoA |
| ギャザー／スキャッター | gather／scatter |
| 演算強度 | arithmetic intensity |
| 理論ピーク、到達率 | peak performance、efficiency |
| マイクロカーネル | micro-kernel |
| パッキング | packing |
| ブロッキング、タイリング | blocking、tiling |
| 外積、内積 | outer product、inner（dot）product |
| 量子化 | quantization |
| 呼び出し側保存、呼び出し先保存 | caller-saved、callee-saved |
| ストリーミングモード | streaming mode（SME） |
| タイル、スライス | tile、slice（SME、AMX） |
| レイテンシ隠蔽 | latency hiding |
| ダイバージェンス | divergence |
| バンクコンフリクト | bank conflict |

次の用語は、定番の日本語訳が見当たらないので、本書では英語のまま使います。

- function multiversioning（第4.8節、第11.4節）
- lazy saving（SMEのZA、第8.2.4節）
- occupancy（第9.7節）
- coalescing（第9章）
