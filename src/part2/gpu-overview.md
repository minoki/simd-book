# GPU 概要

> **[骨子]** 第9章で 4 つの API を書き分けるための共通基盤を作る章。用語は Vulkan / WebGPU / Metal の世代のものを基準とし、CUDA / OpenCL の用語は対応表で受ける（GOAL の指示）。この章に GPU コードは載せず、モデルと語彙だけを扱う。

## 4.1 CPU と GPU の設計思想

- CPU: 大きなキャッシュ・アウトオブオーダー実行・分岐予測で、1 スレッドのレイテンシを減らす。
- GPU: 演算器の割合を増やし、レイテンシは大量のスレッドを切り替えて隠す。
  - 第1.6節で予告した通り、CPU が ILP とアンローリングでやっていることに相当する。
- 図: CPU と GPU のダイ面積配分の模式図（制御・キャッシュ・演算器）。
- SIMT と SIMD の違い:
  - ハードウェアは SIMD だが、プログラマは「1 スレッドのスカラーコード」を書く。
  - **ダイバージェンス**: subgroup 内で分岐が割れると、両方の経路を実行マスク付きで順に実行する。→ 条件分岐のコストが CPU と質的に違う。
  - SIMD の「レーン」= SIMT の「invocation」という対応。

## 4.2 実行モデルと用語

本書の基準語（Vulkan / WebGPU）:

- **invocation**: シェーダの 1 回の実行。CPU で言えば SIMD の 1 レーン。
- **subgroup**: ハードウェアが実際に同期して動かす invocation の束（典型的に 32 または 64）。この単位でのみ低コストな交換命令（shuffle, reduction）が使える。
- **workgroup**: 共有メモリと barrier を共有する invocation の集まり。プログラマが `local_size` で指定する。
- **dispatch**: workgroup を 1〜3 次元に並べた全体。

表（本書の重要表・付録 C にも再掲）:

| 本書 (Vulkan/WebGPU) | CUDA | OpenCL | Metal |
| --- | --- | --- | --- |
| invocation | thread | work-item | thread |
| subgroup | warp (32) | sub-group | SIMD-group (32) |
| workgroup | thread block | work-group | threadgroup |
| dispatch / grid | grid | NDRange | grid |
| workgroup shared memory | shared memory | local memory | threadgroup memory |
| private memory | local / registers | private memory | thread memory |
| storage buffer | global memory | global memory | device buffer |
| barrier | `__syncthreads()` | `barrier()` | `threadgroup_barrier()` |
| compute shader | kernel | kernel | kernel |

- OpenCL の "local memory" と CUDA の "local memory" が正反対の意味である、という有名な罠をここで注意する。本書が新しい世代の用語を基準にする理由でもある。

## 4.3 メモリ階層

- device-local メモリ (storage buffer): 大きいが遅い。数百 GB/s だがレイテンシは数百サイクル。
- workgroup 共有メモリ: 小さく速い。CPU の L1 に相当するが、明示的に管理する点が違う。行列乗算のタイリングはここに載せる（第9.2節）。
- レジスタ (private): 最速。ただし使いすぎると同時に走らせられる workgroup 数が減る（占有率の低下）。
- coalescing: subgroup 内の隣接 invocation が隣接アドレスを読むと 1 回のトランザクションにまとまる。行優先・列優先の選択がそのまま性能に直結する。
  - 図: coalesced なアクセスと strided なアクセスのメモリトランザクション比較。
- バンクコンフリクト: 共有メモリは複数バンクに分かれており、同一バンクへの同時アクセスは直列化する。タイルの幅に +1 のパディングを入れる定番の対策を紹介（第9.2節で実際に使う）。

## 4.4 同期

- workgroup barrier: workgroup 内の全 invocation の待ち合わせ + 共有メモリの可視性。制御フローが割れた状態で barrier に到達してはいけない。
- subgroup 操作: shuffle / broadcast / reduction。barrier なしで交換できる。
- atomics: storage buffer / 共有メモリ上の atomic 演算。
- ホストとデバイスの同期: コマンドバッファ、キュー、フェンス。「dispatch は非同期に積まれる」ことと、計測するときは必ず完了を待つ必要があること（付録 B にも関係）。

## 4.5 API の地図

各 API を 1 段落ずつ。「どのレイヤの API か」「シェーダ言語は何か」「どこで動くか」を書く。

| API | シェーダ言語 | 中間表現 | 動作環境 |
| --- | --- | --- | --- |
| OpenCL | OpenCL C / C++ | SPIR-V (2.1+) | CPU/GPU/FPGA 横断、実装の質にばらつき |
| CUDA | CUDA C++ | PTX | NVIDIA のみ |
| Metal | MSL (C++ ベース) | AIR | Apple プラットフォーム |
| Vulkan | GLSL / HLSL / Slang | SPIR-V | 広い。ただしホスト側が非常に冗長 |
| WebGPU | WGSL | なし | ブラウザ / wgpu / Dawn |

共通の骨格（擬似コードを 1 つだけ載せ、第9章では各 API の差分だけを示す）:

```text
1. デバイスとキューを取得する
2. 入出力バッファを確保し、ホストからデータを書き込む
3. シェーダをコンパイルし、パイプライン（+ バインディングのレイアウト）を作る
4. バッファをバインドし、workgroup 数を指定して dispatch する
5. 完了を待ち、結果を読み戻す
```

## 4.6 占有率と行列演算ユニット

- **占有率 (occupancy)**: 1 つの演算ユニットに同時に常駐できる workgroup / invocation の数。レジスタ使用量と共有メモリ使用量で決まる。
- 「レジスタを増やして再利用を稼ぐ」（= CPU 的な最適化）と「占有率を保ってレイテンシを隠す」がトレードオフになる。第9.3節でこの綱引きを実際に体験する。
- 行列演算ユニット: NVIDIA Tensor Core、Apple の `simdgroup_matrix`、Vulkan の `VK_KHR_cooperative_matrix`、WGSL の subgroup matrix 提案。
  - 「subgroup 全体で 1 つの小行列積を実行する」という抽象。第8章の CPU 側行列命令（AMX / SME）と同じ発想がここにもある、と指摘して第III部につなぐ。
