# GPUを使った行列乗算

> **[骨子]** 構成の方針：最適化の段階（10.1〜10.3）を先に1度だけ説明し、それを4つのAPIで書き分ける（10.4〜10.7）。同じアルゴリズムを4回説明するのは冗長なので、10.4以降はホスト側の骨格とシェーダ言語の差分に集中する。
>
> 検証状況：自動検証環境（VM）にはGPUスタックがないので、この章のコードは自動検証の対象外。実機で測る：
> - Metal: Apple M4 Pro (macOS)
> - OpenCL / Vulkan: AMD Radeon
> - WebGPU: ブラウザ
>
> したがって4つとも実行・測定できる。ただし測定機がAPIごとに違うので、API間でGFLOP/sを直接比べることはできない。比べられるのは「同じ機械の上での、素朴な版 → タイリング → レジスタタイリングの改善幅」である。この制約を章の冒頭で明記し、10.8節の比較表でも数値の直接比較はしない。
>
> コードは `code/gpu/{opencl,webgpu,metal,vulkan}/` に置く。カーネルは可能な限り同じ構造・同じ変数名にして、4つを並べて読めるようにする。

## 10.1 素朴なカーネル

- 1 invocationが `C` の1要素を担当する。
  ```text
  gid = (i, j)
  acc = 0
  for k in 0..N: acc += A[i][k] * B[k][j]
  C[i][j] = acc
  ```
- 何が悪いか（第9.4節の語彙で説明する）：
  - `A[i][k]` はsubgroup内の全invocationが同じ値を読む（ブロードキャストになるので、まだマシ）。
  - `B[k][j]` は `j` について連続なのでcoalesceする。行優先ならこれは意外と悪くない。
  - しかし `A`・`B` をdeviceメモリから `N` 回ずつ読んでいる。演算強度は第5.3節の素朴なCPU実装と同じ0.25 FLOP/byte。
- ここでの教訓：GPUは演算器が多いぶん、メモリ律速にはより簡単に落ちる。ルーフラインの傾きがCPUより険しい。

## 10.2 workgroup共有メモリによるタイリング

- 第5.5節の「値の再利用」をGPUの階層に写す。共有メモリがCPUのL1に相当する。
- `TILE × TILE` のworkgroupを作り、各invocationが `A`・`B` の1要素ずつを共有メモリに載せ、barrierを挟んで `TILE` 回の積和を回す。
  ```text
  for kt in 0..N step TILE:
      As[ty][tx] = A[row][kt + tx]
      Bs[ty][tx] = B[kt + ty][col]
      barrier()
      for k in 0..TILE: acc += As[ty][k] * Bs[k][tx]
      barrier()
  ```
- 演算強度が `TILE` 倍になる。
- バンクコンフリクト（第9.4節）：`As[ty][k]` は `k` について同一列を読むので、`TILE` が32の倍数だと全invocationが同じバンクに当たる。`As[TILE][TILE+1]` とパディングする定番の対策。
- barrierの位置：2つ目のbarrierを忘れると、次の反復のロードが前の反復の読み出しを踏む。制御フローが割れた状態でbarrierに入ってはいけない、という制約も再掲。

## 10.3 1 invocation複数出力（レジスタタイリング）

- 第5.6節の `mr × nr` マイクロカーネルに相当する段階。1 invocationが `C` の `TM × TN` ブロックを担当し、アキュムレータをレジスタに置く。
- `A` の1要素と `B` の `TN` 要素を読んで `TN` 回の積和、これを `TM` 行分。共有メモリからの読み出し回数が `1/TM`・`1/TN` になる。
- ベクトル型ロード：`float4` でロードして4要素まとめて扱う。メモリトランザクション数が減る。
- 占有率とのトレードオフ（第9.7節の回収）：
  - `TM × TN` を大きくするとレジスタ使用量が増え、同時に常駐できるworkgroup数が減る → レイテンシを隠せなくなる。
  - CPUでは「アキュムレータは多いほどよい（レジスタが尽きるまで）」だったが、GPUでは途中に最適点がある。この違いがCPUとGPUの設計思想の差を最もよく表している。
  - 表：`TM × TN` を変えたときのレジスタ数・理論占有率・演算強度。
- ここまでで「教科書的なGPU GEMM」は完成。以降はAPI別の書き方の話になる。

## 10.4 OpenCL実装

- 測定機：AMD Radeon。
- 最初に置く理由：ホストAPIが素のCで、第9.6節の5ステップがそのまま見えるため。
- ホスト側：`clGetPlatformIDs` → `clCreateContext` → `clCreateCommandQueue` → `clCreateBuffer` → `clCreateProgramWithSource` / `clBuildProgram` → `clSetKernelArg` → `clEnqueueNDRangeKernel` → `clEnqueueReadBuffer`。
- カーネル言語（OpenCL C）：`__kernel`, `__global`, `__local`, `get_global_id`, `get_local_id`, `barrier(CLK_LOCAL_MEM_FENCE)`。
- 用語の注意を再掲：OpenCLの `__local` は「workgroup共有メモリ」であって、CUDAの"local memory"（invocation私有）とは逆。
- 計測：`clEnqueueNDRangeKernel` はイベントを取り、`CL_PROFILING_COMMAND_START/END` で測る（付録B）。
- 現状の位置づけ：広く動くが、ベンダーの実装品質にばらつきがある。新しい機能（行列ユニット等）へのアクセスは弱い。

## 10.5 WebGPU / WGSL実装

- 実行環境の選択肢：ブラウザ（JavaScript / TypeScript）、Rustのwgpu、C++のDawn。
  - **本書はブラウザ+ WGSLを採る**。読者が最も追試しやすく、また同じコードがApple GPUでもRadeonでも走るため。HTML + JSの完全なサンプルを載せる。
  - 同一のWGSLコードをM4 ProとRadeonの両方で走らせて比べられるのはWebGPUだけである。移植性の実演として、この節で両方の数値を出す。
- ホスト側：`navigator.gpu.requestAdapter()` → `requestDevice()` → `createBuffer` → `createShaderModule` → `createComputePipeline` → `createBindGroup` → `beginComputePass` / `dispatchWorkgroups` → `mapAsync` で読み戻し。
- WGSL: `@group(0) @binding(0) var<storage, read> a: array<f32>;`, `var<workgroup> As: array<f32, ...>;`, `@compute @workgroup_size(16, 16)`, `workgroupBarrier()`。
- WGSLの制約：ポインタが弱い、`workgroup_size` はコンパイル時定数（オーバーライド定数で緩和）、行列型はあるが小さい（`mat4x4<f32>` まで）。
- 読み戻しにステージングバッファが必要なこと（`MAP_READ` と `STORAGE` が同時に付けられない）。
- 計測：`timestamp-query` フィーチャ、あるいはホスト側で複数回のdispatchをまとめて測る。

## 10.6 Metal / MSL実装

- 測定機：Apple M4 Pro（macOS）。ユニファイドメモリなので、他の3つとはメモリ転送の扱いが根本的に違う点に注意して測る。
- ホスト側はObjective-CまたはSwift: `MTLCreateSystemDefaultDevice` → `newBufferWithLength` → `newLibraryWithSource` → `newComputePipelineStateWithFunction` → `MTLCommandBuffer` / `MTLComputeCommandEncoder` → `dispatchThreadgroups` → `waitUntilCompleted`。
- MSLはC++ベース：`kernel void`, `device float*`, `threadgroup float*`, `[[thread_position_in_grid]]`, `[[threadgroup_position_in_grid]]`, `threadgroup_barrier(mem_flags::mem_threadgroup)`。
- `simdgroup_matrix`: `simdgroup_float8x8` と `simdgroup_multiply_accumulate`。第9.7節・第8.7節で触れた「subgroup全体で小行列積」の実物。SIMD-group 32スレッドが協調して8×8の行列積を実行する。
  - これを使った版と使わない版の比較を載せると、第8章のCPU側行列命令との対比が効く。
- Apple GPUの特徴：ユニファイドメモリなので、ホストとデバイスの間で明示的にコピーする必要がない（`MTLStorageModeShared`）。他の3つと大きく違う点なので強調する。ただし、次の2点を併せて書く。
  - **「転送が要らない」＝「何も考えなくてよい」ではない**。バッファにはストレージモード（`shared` / `private` / `managed` / `memoryless`）があり、どれを選ぶかで可視性の扱いが変わる。`managed` ではCPU側の変更を `didModifyRange:` で、GPU側の変更を `synchronizeResource:` で明示的に反映させる必要がある。Apple Siliconの `shared` バッファではハードウェアがコヒーレンシを見てくれると理解しているが、筆者はここに確信がないので、本書では「コマンドバッファの完了を待ってから読む」という安全側の作法で統一し、断定は避ける。少なくともGPUの書き込みが見えるタイミングは完了待ちで規定されるので、計測にも正当性検証にも支障はない。
  - **Metal＝ユニファイドメモリではない**。Metalが出た当初のMacはIntel + AMDのディスクリートGPUという構成があり、そこではGPU側に別のメモリがあって `managed` モードが要った。ユニファイドメモリなのはApple Siliconだからであって、APIの性質ではない。本書がM4 Proで測った数字を「Metalは転送が要らないから速い」と一般化してはいけない、という注意をここに書く。
  - 測定上の含意：転送時間を含めるか含めないかという議論（付録B.6）が、環境によって意味を変える。ユニファイドメモリの機械では「含めても小さい」が、ディスクリートGPUでは「PCIe越しの往復が支配的」になりうる。第10.8節の比較では、この差が測定機の差として効いていることを明記する。

## 10.7 Vulkan / SPIR-V実装

- 測定機：AMD Radeon。
- ホスト側がかなり冗長であることを正直に書く。インスタンス生成 → 物理デバイス選択 → 論理デバイスとキュー → バッファとデバイスメモリ（メモリタイプの選択！）→ ディスクリプタセットレイアウト/プール/セット → シェーダモジュール → パイプラインレイアウト → コンピュートパイプライン → コマンドバッファ記録 → サブミット → フェンス待ち。
  - 完全なホストコードは載せず、要点と行数だけを示して、リポジトリのコードを参照させる（載せると章が破綻するため）。
- シェーダはGLSLを `glslc` / `glslangValidator` でSPIR-Vにコンパイル。`layout(std430, binding=0) buffer`, `shared float As[]`, `layout(local_size_x=16, local_size_y=16) in;`, `barrier()`。
- `VK_KHR_cooperative_matrix`: `coopmat<float32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>` のような型で、subgroup協調の行列積を書く。Metalの `simdgroup_matrix` と同じ抽象のVulkan版。
- Slang / HLSLという選択肢にも一言触れる。

## 10.8 比較と考察

- 表（この章のまとめ）。GFLOP/sは測定機が違うので載せない。載せるのは性質の比較だけ：

| | OpenCL | WebGPU | Metal | Vulkan |
| --- | --- | --- | --- | --- |
| ホスト側の行数（同じ処理） | 中 | 小 | 中 | 大 |
| シェーダ言語 | OpenCL C | WGSL | MSL (C++) | GLSL/HLSL/Slang |
| 動く範囲 | 広い（品質にばらつき） | ブラウザ+ネイティブ | Appleのみ | 広い |
| 行列ユニットへのアクセス | 弱い | 提案段階 | `simdgroup_matrix` | `cooperative_matrix` |
| 追試のしやすさ | 中 | 高 | 高（Macがあれば） | 低 |
| 本書での測定機 | Radeon | M4 ProとRadeonの両方 | M4 Pro | Radeon |

- ベンダーBLAS（cuBLAS / MPS / rocBLAS）に負ける理由：
  - アーキテクチャ固有のタイルサイズを、行列サイズごとに自動チューニングしている。
  - 行列ユニットを前提とした専用のデータレイアウト（swizzle）。
  - 非同期コピー、ダブルバッファリングによるロードと演算のオーバーラップ。
  - アセンブリ（SASS等）レベルでの命令スケジューリング。
- 第II部・第III部を通したまとめ：CPUでもGPUでも、やっていることは「メモリ階層の各段で値を何回使い回すか」という同じ問題であった。命令セットの違い（第2章）や実行モデルの違い（第9章）は、その同じ問題の解き方の違いに過ぎない、と締める。
