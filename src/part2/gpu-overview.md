# GPU概要

> **[骨子]** 第10章で4つのAPIを書き分けるための共通基盤を作る章。用語はVulkan / WebGPU / Metalの世代のものを基準とし、CUDA / OpenCLの用語は対応表で受ける（GOALの指示）。この章にGPUコードは載せず、モデルと語彙だけを扱う。

## 5.1 CPUとGPUの設計思想

- CPU: 大きなキャッシュ・アウトオブオーダー実行・分岐予測で、1スレッドのレイテンシを減らす。
- GPU: 演算器の割合を増やし、レイテンシは大量のスレッドを切り替えて隠す。
  - 第1.6節で予告した通り、CPUがILPとアンローリングでやっていることに相当する。
- 図：CPUとGPUのダイ面積配分の模式図（制御・キャッシュ・演算器）。
- SIMTとSIMDの違い：
  - ハードウェアはSIMDだが、プログラマは「1スレッドのスカラーコード」を書く。
  - **ダイバージェンス**：subgroup内で分岐が割れると、両方の経路を実行マスク付きで順に実行する。→ 条件分岐のコストがCPUと質的に違う。
  - SIMDの「レーン」= SIMTの「invocation」という対応。

## 5.2 ループがgridになる

用語の話に入る前に、CPUのコードとGPUのコードがどう対応するのかを、ベクトル加算で見ておく。第4章でさんざん書いたあの `c[i] = a[i] + b[i]` である。

### 5.2.1 CPU側のループ

```c
void vecadd(size_t n, float c[restrict n], const float a[restrict n], const float b[restrict n]) {
    for (size_t i = 0; i < n; i++)
        c[i] = a[i] + b[i];
}
```

第1章の言い方では、これは `n` 個の演算を時間方向に並べたものである。SIMD化すれば、そのうち4個や8個ずつが空間方向に移る。

### 5.2.2 GPU側のシェーダ

同じ処理をWGSL（WebGPUのシェーダ言語）で書くと、こうなる。

```wgsl
@group(0) @binding(0) var<storage, read>       a : array<f32>;
@group(0) @binding(1) var<storage, read>       b : array<f32>;
@group(0) @binding(2) var<storage, read_write> c : array<f32>;

@compute @workgroup_size(64)
fn vecadd(@builtin(global_invocation_id) gid : vec3<u32>) {
    let i = gid.x;
    if (i < arrayLength(&a)) {
        c[i] = a[i] + b[i];
    }
}
```

- **ループが消えている**。ここが最初の驚きどころ。`for` に相当するものはシェーダの中にはなく、ホスト側が「この関数を `n` 回ぶん起動してくれ」と指示する。
  ```js
  pass.dispatchWorkgroups(Math.ceil(n / 64));   // ホスト側でこう呼ぶ
  ```
- シェーダの本体はループ1回分の中身だけを書く。`i` はループ変数ではなく、「自分は何番目の起動なのか」を訊いて得る値である（`global_invocation_id`）。
- `@workgroup_size(64)` は「64個ずつまとめて起動する」という指定。`n` が64の倍数でないと余分に起動されるので、`if (i < ...)` で弾いている。CPUの剰余ループに相当するものがここにある。
- 対応関係を表にする。

| CPUのループ | GPU |
| --- | --- |
| ループ本体 | シェーダ（カーネル）の本体 |
| ループ変数 `i` | `global_invocation_id`（自分の番号を訊く） |
| 反復回数 `n` | dispatchのサイズ（ホストが指定） |
| ループのアンロール段数 | `workgroup_size` |
| 剰余ループ | 範囲外を `if` で弾く |
| 反復の順序 | 決まっていない（どの順で走るかは不定） |

### 5.2.3 何が違うのか

- **反復の順序が決まっていない**のが大きな違いである。CPUのループは `i = 0, 1, 2, ...` の順に走るが、GPUの起動は同時にも走るし、順序も保証されない。反復間に依存関係があるループは、そのままでは移せない。
  - 第1.2節で「空間方向に配れるのは独立な演算だけ」と書いたが、GPUはその制約をプログラミングモデルの側に持ち上げたものだと言える。CPUでは「独立ならSIMD化できる」だったのが、GPUでは「独立でないと書けない」になっている。
  - 総和のような依存関係のある計算は、書き方そのものを変えることになる（段階的なリダクション）。本書では扱わないが、第4.7節の話がGPUではどうなるかは考えてみる価値がある。
- 1起動あたりの仕事が小さくてよい。CPUなら関数呼び出し1回に見合う仕事が要るが、GPUの1 invocationは「配列要素1個の加算」でも成立する。その代わり、数万〜数百万個を同時に走らせることが前提になる。
- 逆に言えば、GPUで速くするには十分な数のinvocationが要る。小さい問題では起動のオーバーヘッドとデータ転送に負ける。第10.1節でこれを実感する。

## 5.3 実行モデルと用語

本書の基準語（Vulkan / WebGPU）：

- **invocation**: シェーダの1回の実行。CPUで言えばSIMDの1レーン。
- **subgroup**: ハードウェアが実際に同期して動かすinvocationの束（典型的に32または64）。この単位でのみ低コストな交換命令（shuffle, reduction）が使える。
- **workgroup**: 共有メモリとbarrierを共有するinvocationの集まり。プログラマが `local_size` で指定する。
- **dispatch**: workgroupを1〜3次元に並べた全体。

表（本書の重要表・付録Cにも再掲）：

| 本書（Vulkan/WebGPU） | CUDA | OpenCL | Metal |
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

- OpenCLの"local memory"とCUDAの"local memory"が正反対の意味である、という有名な罠をここで注意する。本書が新しい世代の用語を基準にする理由でもある。

## 5.4 メモリ階層

- device-localメモリ（storage buffer）：大きいが遅い。数百GB/sだがレイテンシは数百サイクル。
- workgroup共有メモリ：小さく速い。CPUのL1に相当するが、明示的に管理する点が違う。行列乗算のタイリングはここに載せる（第10.2節）。
- レジスタ（private）：最速。ただし使いすぎると同時に走らせられるworkgroup数が減る（占有率の低下）。
- coalescing: subgroup内の隣接invocationが隣接アドレスを読むと1回のトランザクションにまとまる。行優先・列優先の選択がそのまま性能に直結する。
  - 図：coalescedなアクセスとstridedなアクセスのメモリトランザクション比較。
- バンクコンフリクト：共有メモリは複数バンクに分かれており、同一バンクへの同時アクセスは直列化する。タイルの幅に+1のパディングを入れる定番の対策を紹介（第10.2節で実際に使う）。

## 5.5 同期

- workgroup barrier: workgroup内の全invocationの待ち合わせ+共有メモリの可視性。制御フローが割れた状態でbarrierに到達してはいけない。
- subgroup操作：shuffle / broadcast / reduction。barrierなしで交換できる。
- atomics: storage buffer /共有メモリ上のatomic演算。
- ホストとデバイスの同期：コマンドバッファ、キュー、フェンス。「dispatchは非同期に積まれる」ことと、計測するときは必ず完了を待つ必要があること（付録Bにも関係）。

## 5.6 APIの地図

各APIを1段落ずつ。「どのレイヤのAPIか」「シェーダ言語は何か」「どこで動くか」を書く。

| API | シェーダ言語 | 中間表現 | 動作環境 |
| --- | --- | --- | --- |
| OpenCL | OpenCL C / C++ | SPIR-V (2.1+) | CPU/GPU/FPGA横断、実装の質にばらつき |
| CUDA | CUDA C++ | PTX | NVIDIAのみ |
| Metal | MSL（C++ベース） | AIR | Appleプラットフォーム |
| Vulkan | GLSL / HLSL / Slang | SPIR-V | 広い。ただしホスト側が非常に冗長 |
| WebGPU | WGSL | なし | ブラウザ/ wgpu / Dawn |

共通の骨格（擬似コードを1つだけ載せ、第10章では各APIの差分だけを示す）：

```text
1. デバイスとキューを取得する
2. 入出力バッファを確保し、ホストからデータを書き込む
3. シェーダをコンパイルし、パイプライン（+ バインディングのレイアウト）を作る
4. バッファをバインドし、workgroup 数を指定して dispatch する
5. 完了を待ち、結果を読み戻す
```

## 5.7 占有率と行列演算ユニット

- **占有率（occupancy）**：1つの演算ユニットに同時に常駐できるworkgroup / invocationの数。レジスタ使用量と共有メモリ使用量で決まる。
- 「レジスタを増やして再利用を稼ぐ」（= CPU的な最適化）と「占有率を保ってレイテンシを隠す」がトレードオフになる。第10.3節でこの綱引きを実際に体験する。
- 行列演算ユニット：NVIDIA Tensor Core、Appleの `simdgroup_matrix`、Vulkanの `VK_KHR_cooperative_matrix`、WGSLのsubgroup matrix提案。
  - 「subgroup全体で1つの小行列積を実行する」という抽象。第9章のCPU側行列命令（AMX / SME）と同じ発想がここにもある、と指摘して第III部につなぐ。
