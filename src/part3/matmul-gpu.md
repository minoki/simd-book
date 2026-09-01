# GPU を使った行列乗算

> **[骨子]** 構成の方針: 最適化の段階（9.1〜9.3）を先に 1 度だけ説明し、それを 4 つの API で書き分ける（9.4〜9.7）。同じアルゴリズムを 4 回説明するのは冗長なので、9.4 以降はホスト側の骨格とシェーダ言語の差分に集中する。
>
> 検証状況: 自動検証環境（VM）には GPU スタックがないので、この章のコードは自動検証の対象外。実機で測る:
> - Metal: Apple M4 Pro (macOS)
> - OpenCL / Vulkan: AMD Radeon
> - WebGPU: ブラウザ
>
> したがって 4 つとも実行・測定できる。ただし測定機が API ごとに違うので、API 間で GFLOP/s を直接比べることはできない。比べられるのは「同じ機械の上での、素朴な版 → タイリング → レジスタタイリングの改善幅」である。この制約を章の冒頭で明記し、9.8 節の比較表でも数値の直接比較はしない。
>
> コードは `code/gpu/{opencl,webgpu,metal,vulkan}/` に置く。カーネルは可能な限り同じ構造・同じ変数名にして、4 つを並べて読めるようにする。

## 9.1 素朴なカーネル

- 1 invocation が `C` の 1 要素を担当する。
  ```text
  gid = (i, j)
  acc = 0
  for k in 0..N: acc += A[i][k] * B[k][j]
  C[i][j] = acc
  ```
- 何が悪いか（第4.3節の語彙で説明する）:
  - `A[i][k]` は subgroup 内の全 invocation が同じ値を読む（ブロードキャストになるので、まだマシ）。
  - `B[k][j]` は `j` について連続なので coalesce する。行優先ならこれは意外と悪くない。
  - しかし `A`・`B` を device メモリから `N` 回ずつ読んでいる。演算強度は第5.3節の素朴な CPU 実装と同じ 0.25 FLOP/byte。
- ここでの教訓: GPU は演算器が多いぶん、メモリ律速にはより簡単に落ちる。ルーフラインの傾きが CPU より険しい。

## 9.2 workgroup 共有メモリによるタイリング

- 第5.5節の「値の再利用」を GPU の階層に写す。共有メモリが CPU の L1 に相当する。
- `TILE × TILE` の workgroup を作り、各 invocation が `A`・`B` の 1 要素ずつを共有メモリに載せ、barrier を挟んで `TILE` 回の積和を回す。
  ```text
  for kt in 0..N step TILE:
      As[ty][tx] = A[row][kt + tx]
      Bs[ty][tx] = B[kt + ty][col]
      barrier()
      for k in 0..TILE: acc += As[ty][k] * Bs[k][tx]
      barrier()
  ```
- 演算強度が `TILE` 倍になる。
- バンクコンフリクト（第4.3節）: `As[ty][k]` は `k` について同一列を読むので、`TILE` が 32 の倍数だと全 invocation が同じバンクに当たる。`As[TILE][TILE+1]` とパディングする定番の対策。
- barrier の位置: 2 つ目の barrier を忘れると、次の反復のロードが前の反復の読み出しを踏む。制御フローが割れた状態で barrier に入ってはいけない、という制約も再掲。

## 9.3 1 invocation 複数出力（レジスタタイリング）

- 第5.6節の `mr × nr` マイクロカーネルに相当する段階。1 invocation が `C` の `TM × TN` ブロックを担当し、アキュムレータをレジスタに置く。
- `A` の 1 要素と `B` の `TN` 要素を読んで `TN` 回の積和、これを `TM` 行分。共有メモリからの読み出し回数が `1/TM`・`1/TN` になる。
- ベクトル型ロード: `float4` でロードして 4 要素まとめて扱う。メモリトランザクション数が減る。
- 占有率とのトレードオフ（第4.6節の回収）:
  - `TM × TN` を大きくするとレジスタ使用量が増え、同時に常駐できる workgroup 数が減る → レイテンシを隠せなくなる。
  - CPU では「アキュムレータは多いほどよい（レジスタが尽きるまで）」だったが、GPU では途中に最適点がある。この違いが CPU と GPU の設計思想の差を最もよく表している。
  - 表: `TM × TN` を変えたときのレジスタ数・理論占有率・演算強度。
- ここまでで「教科書的な GPU GEMM」は完成。以降は API 別の書き方の話になる。

## 9.4 OpenCL 実装

- 測定機: AMD Radeon。
- 最初に置く理由: ホスト API が素の C で、第4.5節の 5 ステップがそのまま見えるため。
- ホスト側: `clGetPlatformIDs` → `clCreateContext` → `clCreateCommandQueue` → `clCreateBuffer` → `clCreateProgramWithSource` / `clBuildProgram` → `clSetKernelArg` → `clEnqueueNDRangeKernel` → `clEnqueueReadBuffer`。
- カーネル言語 (OpenCL C): `__kernel`, `__global`, `__local`, `get_global_id`, `get_local_id`, `barrier(CLK_LOCAL_MEM_FENCE)`。
- 用語の注意を再掲: OpenCL の `__local` は「workgroup 共有メモリ」であって、CUDA の "local memory"（invocation 私有）とは逆。
- 計測: `clEnqueueNDRangeKernel` はイベントを取り、`CL_PROFILING_COMMAND_START/END` で測る（付録 B）。
- 現状の位置づけ: 広く動くが、ベンダーの実装品質にばらつきがある。新しい機能（行列ユニット等）へのアクセスは弱い。

## 9.5 WebGPU / WGSL 実装

- 実行環境の選択肢: ブラウザ（JavaScript / TypeScript）、Rust の wgpu、C++ の Dawn。
  - **本書はブラウザ + WGSL を採る**。読者が最も追試しやすく、また同じコードが Apple GPU でも Radeon でも走るため。HTML + JS の完全なサンプルを載せる。
  - 同一の WGSL コードを M4 Pro と Radeon の両方で走らせて比べられるのは WebGPU だけである。移植性の実演として、この節で両方の数値を出す。
- ホスト側: `navigator.gpu.requestAdapter()` → `requestDevice()` → `createBuffer` → `createShaderModule` → `createComputePipeline` → `createBindGroup` → `beginComputePass` / `dispatchWorkgroups` → `mapAsync` で読み戻し。
- WGSL: `@group(0) @binding(0) var<storage, read> a: array<f32>;`, `var<workgroup> As: array<f32, ...>;`, `@compute @workgroup_size(16, 16)`, `workgroupBarrier()`。
- WGSL の制約: ポインタが弱い、`workgroup_size` はコンパイル時定数（オーバーライド定数で緩和）、行列型はあるが小さい (`mat4x4<f32>` まで)。
- 読み戻しにステージングバッファが必要なこと（`MAP_READ` と `STORAGE` が同時に付けられない）。
- 計測: `timestamp-query` フィーチャ、あるいはホスト側で複数回の dispatch をまとめて測る。

## 9.6 Metal / MSL 実装

- 測定機: Apple M4 Pro (macOS)。ユニファイドメモリなので、他の 3 つとはメモリ転送の扱いが根本的に違う点に注意して測る。
- ホスト側は Objective-C または Swift: `MTLCreateSystemDefaultDevice` → `newBufferWithLength` → `newLibraryWithSource` → `newComputePipelineStateWithFunction` → `MTLCommandBuffer` / `MTLComputeCommandEncoder` → `dispatchThreadgroups` → `waitUntilCompleted`。
- MSL は C++ ベース: `kernel void`, `device float*`, `threadgroup float*`, `[[thread_position_in_grid]]`, `[[threadgroup_position_in_grid]]`, `threadgroup_barrier(mem_flags::mem_threadgroup)`。
- `simdgroup_matrix`: `simdgroup_float8x8` と `simdgroup_multiply_accumulate`。第4.6節・第8.7節で触れた「subgroup 全体で小行列積」の実物。SIMD-group 32 スレッドが協調して 8×8 の行列積を実行する。
  - これを使った版と使わない版の比較を載せると、第8章の CPU 側行列命令との対比が効く。
- Apple GPU の特徴: ユニファイドメモリなので明示的な転送が不要（`MTLStorageModeShared`）。これは他の 3 つと大きく違う点なので強調する。

## 9.7 Vulkan / SPIR-V 実装

- 測定機: AMD Radeon。
- ホスト側が圧倒的に冗長であることを正直に書く。インスタンス生成 → 物理デバイス選択 → 論理デバイスとキュー → バッファとデバイスメモリ（メモリタイプの選択！）→ ディスクリプタセットレイアウト / プール / セット → シェーダモジュール → パイプラインレイアウト → コンピュートパイプライン → コマンドバッファ記録 → サブミット → フェンス待ち。
  - 完全なホストコードは載せず、要点と行数だけを示して、リポジトリのコードを参照させる（載せると章が破綻するため）。
- シェーダは GLSL を `glslc` / `glslangValidator` で SPIR-V にコンパイル。`layout(std430, binding=0) buffer`, `shared float As[]`, `layout(local_size_x=16, local_size_y=16) in;`, `barrier()`。
- `VK_KHR_cooperative_matrix`: `coopmat<float32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>` のような型で、subgroup 協調の行列積を書く。Metal の `simdgroup_matrix` と同じ抽象の Vulkan 版。
- Slang / HLSL という選択肢にも一言触れる。

## 9.8 比較と考察

- 表（この章の結論）。GFLOP/s は測定機が違うので載せない。載せるのは性質の比較だけ:

| | OpenCL | WebGPU | Metal | Vulkan |
| --- | --- | --- | --- | --- |
| ホスト側の行数（同じ処理） | 中 | 小 | 中 | 大 |
| シェーダ言語 | OpenCL C | WGSL | MSL (C++) | GLSL/HLSL/Slang |
| 動く範囲 | 広い（品質にばらつき） | ブラウザ + ネイティブ | Apple のみ | 広い |
| 行列ユニットへのアクセス | 弱い | 提案段階 | `simdgroup_matrix` | `cooperative_matrix` |
| 追試のしやすさ | 中 | 高 | 高 (Mac があれば) | 低 |
| 本書での測定機 | Radeon | M4 Pro と Radeon の両方 | M4 Pro | Radeon |

- ベンダー BLAS（cuBLAS / MPS / rocBLAS）に負ける理由:
  - アーキテクチャ固有のタイルサイズを、行列サイズごとに自動チューニングしている。
  - 行列ユニットを前提とした専用のデータレイアウト（swizzle）。
  - 非同期コピー、ダブルバッファリングによるロードと演算のオーバーラップ。
  - アセンブリ（SASS 等）レベルでの命令スケジューリング。
- 第III部全体のまとめ: CPU でも GPU でも、やっていることは「メモリ階層の各段で値を何回使い回すか」という同じ問題であった。命令セットの違い（第2章）や実行モデルの違い（第4章）は、その同じ問題の解き方の違いに過ぎない、と締める。
