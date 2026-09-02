# GPU概要

> **[骨子]** 第10章で4つのAPIを書き分けるための共通基盤を作る章。用語はVulkan / WebGPU / Metalの世代のものを基準とし、CUDA / OpenCLの用語は対応表で受ける（GOALの指示）。この章にGPUコードは載せず、モデルと語彙だけを扱う。
>
> 章の位置：第II部でCPUの行列乗算を最後（行列アクセラレータ）までやった後にGPUへ入る。ブロッキング、値の再利用、レジスタタイリング、2次元の行列演算ユニットといった概念を先に持っていれば、GPUのプログラミングモデルは「同じ問題を別の階層で解く話」として読める。
>
> 筆者はGPUの専門家ではないので、ハードウェアの内部構造には踏み込まない。ダイ面積の配分がどうこうという話は自信を持って語れる範囲を超えるので扱わず、プログラマから観測できるもの（実行モデル、メモリの見え方、性能の傾向）に限る。

## 9.1 CPUとGPUの設計思想

- CPU: 大きなキャッシュ・アウトオブオーダー実行・分岐予測で、1スレッドのレイテンシを減らす。
- GPU: 演算器の割合を増やし、レイテンシは大量のスレッドを切り替えて隠す。
  - 第1.6節で予告した通り、CPUがILPとアンローリングでやっていることに相当する。
- この違いを「ダイ面積の配分」の図で説明するのが定番だが、本書ではやらない。筆者がダイの実装を語れるわけではないからである。代わりに、プログラマから観測できる差として次を挙げる：1スレッドあたりのキャッシュが小さいこと、同時に走らせるべきスレッド数が桁違いに多いこと、条件分岐のコストの質が違うこと。
- SIMTとSIMDの違い：
  - ハードウェアはSIMDだが、プログラマは「1スレッドのスカラーコード」を書く。
  - **ダイバージェンス**：subgroup内で分岐が割れると、両方の経路を実行マスク付きで順に実行する。→ 条件分岐のコストがCPUと質的に違う。
  - SIMDの「レーン」= SIMTの「invocation」という対応。

## 9.2 ループがgridになる

用語の話に入る前に、CPUのコードとGPUのコードがどう対応するのかを、ベクトル加算で見ておく。第4章でさんざん書いたあの `c[i] = a[i] + b[i]` である。

### 9.2.1 CPU側のループ

```c
void vecadd(size_t n, float c[restrict n], const float a[restrict n], const float b[restrict n]) {
    for (size_t i = 0; i < n; i++)
        c[i] = a[i] + b[i];
}
```

第1章の言い方では、これは `n` 個の演算を時間方向に並べたものである。SIMD化すれば、そのうち4個や8個ずつが空間方向に移る。

### 9.2.2 GPU側のシェーダ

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

### 9.2.3 何が違うのか

- **反復の順序が決まっていない**のが大きな違いである。CPUのループは `i = 0, 1, 2, ...` の順に走るが、GPUの起動は同時にも走るし、順序も保証されない。反復間に依存関係があるループは、そのままでは移せない。
  - 第1.2節で「空間方向に配れるのは独立な演算だけ」と書いたが、GPUはその制約をプログラミングモデルの側に持ち上げたものだと言える。CPUでは「独立ならSIMD化できる」だったのが、GPUでは「独立でないと書けない」になっている。
  - 総和のような依存関係のある計算は、書き方そのものを変えることになる（段階的なリダクション）。本書では扱わないが、第4.7節の話がGPUではどうなるかは考えてみる価値がある。
- 1起動あたりの仕事が小さくてよい。CPUなら関数呼び出し1回に見合う仕事が要るが、GPUの1 invocationは「配列要素1個の加算」でも成立する。その代わり、数万〜数百万個を同時に走らせることが前提になる。
- 逆に言えば、GPUで速くするには十分な数のinvocationが要る。小さい問題では起動のオーバーヘッドとデータ転送に負ける。第10.1節でこれを実感する。

### 9.2.4 gridの次元と、階層の作り方

- dispatchは1〜3次元に並べられる。2次元でdispatchすれば、CPU側の二重ループ `for (i) for (j)` に対応する。行列乗算のように出力が2次元なら、素直に2次元で起動する（第10.1節）。
  ```js
  pass.dispatchWorkgroups(Math.ceil(n / 16), Math.ceil(m / 16));  // 2次元
  ```
- ここで第1.4節の話が効いてくる。GPUの起動はdispatch → workgroup → subgroup → invocationという階層になっており、これは空間方向の階層そのものである。CPUと違うのは、**階層の形をプログラマが書く**という点である。
  - CPUでは、SIMDのレーン数もコアの数もハードウェアが決めていて、プログラマは時間方向のループを書き、その一部をコンパイラとOSに空間方向へ配ってもらう。
  - GPUでは、`workgroup_size` とdispatchのサイズという形で、階層の各段に何個ずつ割り当てるかを自分で決める。つまり、CPUで多重ループとして書いていたものの外側何段かを、そのまま空間方向の階層として書き下すことになる。
- 対応を表にする。

| CPUの多重ループ | GPU |
| --- | --- |
| 最も外側のループ | dispatchの次元（workgroupの並び） |
| 中間のループ | workgroup内のinvocationの並び（`workgroup_size`） |
| ハードウェアが同期して動かす束 | subgroup（プログラマは大きさを選べない） |
| 最も内側に残るループ | シェーダ本体に書かれたループ（第10.3節の `TM × TN`） |

- 「内側の階層ほど近いメモリを触る」という第1.4.3節の原則も、そのまま持ち込める。隣接するinvocationに隣接アドレスを読ませればcoalescingが効き（第9.4節）、同じworkgroupに載せたinvocation同士は共有メモリで値を交換できる。どのループをどの段に割り当てるかが、そのままメモリの近さを決める。
- 全部を空間方向に展開しなければならないわけではない点にも注意したい。1 invocationに複数個の出力を担当させ、シェーダの中にループを残すほうが速いことがある（第10.3節）。GPUでも「どこまでを空間に置き、どこからを時間に残すか」は選択の対象である。

## 9.3 実行モデルと用語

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

## 9.4 メモリ階層

- device-localメモリ（storage buffer）：大きいが遅い。数百GB/sだがレイテンシは数百サイクル。
- workgroup共有メモリ：小さく速い。CPUのL1に相当するが、明示的に管理する点が違う。行列乗算のタイリングはここに載せる（第10.2節）。
- レジスタ（private）：最速。ただし使いすぎると同時に走らせられるworkgroup数が減る（占有率の低下）。
- coalescing: subgroup内の隣接invocationが隣接アドレスを読むと1回のトランザクションにまとまる。行優先・列優先の選択がそのまま性能に直結する。
  - 図：coalescedなアクセスとstridedなアクセスのメモリトランザクション比較。
- バンクコンフリクト：共有メモリは複数バンクに分かれており、同一バンクへの同時アクセスは直列化する。タイルの幅に+1のパディングを入れる定番の対策を紹介（第10.2節で実際に使う）。

## 9.5 同期

- workgroup barrier: workgroup内の全invocationの待ち合わせ+共有メモリの可視性。制御フローが割れた状態でbarrierに到達してはいけない。
- subgroup操作：shuffle / broadcast / reduction。barrierなしで交換できる。
- atomics: storage buffer /共有メモリ上のatomic演算。
- ホストとデバイスの同期：コマンドバッファ、キュー、フェンス。「dispatchは非同期に積まれる」ことと、計測するときは必ず完了を待つ必要があること（付録Bにも関係）。

## 9.6 APIの地図

各APIを1段落ずつ。「どのレイヤのAPIか」「シェーダ言語は何か」「どこで動くか」を書く。

| API | シェーダ言語 | 中間表現 | 動作環境 |
| --- | --- | --- | --- |
| OpenCL | OpenCL C / C++ | SPIR-V (2.1+) | CPU/GPU/FPGA横断、実装の質にばらつき |
| CUDA | CUDA C++ | PTX | NVIDIAのみ |
| Metal | MSL（C++ベース） | AIR（仕様非公開） | Appleプラットフォーム |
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

中間表現についての注：

- SPIR-VとPTXは仕様が公開されており、コンパイラを書く側から見て当てにできる。
- MetalのAIRはそうではない。Apple公式には仕様が公開されておらず、LLVM bitcodeを土台にしていることや、リバースエンジニアリングした人がいることは知られているものの、公開仕様として頼れるものではない。Metalを使う側は基本的にMSLのソースかAppleのツールが吐いた `.metallib` を扱うことになる。
- WebGPUには中間表現がなく、WGSLのソースをそのまま渡す。実装側でその都度コンパイルされる。

### 9.6.1 環境ごとにAPIもシェーダ言語も違う、という話

- 上の表を見て思うのは、要するに全部バラバラだということである。ホストAPIが違うのはまだしも、シェーダ言語まで別物である。同じ行列乗算のカーネルを、第10章では4つの言語で4回書くことになる。
- CPUのSIMDでもISAごとにintrinsicsを書き直すことになるが（第4章）、少なくとも言語はCのままだった。GPUでは書き直しの単位が言語そのものになる。
- そこで、**WebGPUとWGSLをブラウザの外でも使おう**という発想が出てくる。Rustのwgpu、C++のDawnを使えば、ネイティブアプリからWebGPUのAPIを叩ける。裏側でVulkan / Metal / D3D12に振り分けてくれるので、1つのシェーダ言語で複数のプラットフォームを覆える。本書が第10.5節でWebGPUを重視するのもこの理由による。
- ただし、これで全部解決とはいかない。WGSLは複数の実装の最大公約数として設計されているぶん、表現力が足りない場面がある。行列演算ユニットへのアクセスやsubgroup操作は提案段階のものが多く、`f16` の扱いも拡張任せ、ポインタも弱い（第10.5節）。性能を最後まで追うと、結局はネイティブのAPIとシェーダ言語に降りることになりがちである。
- 「移植性のある層で書き、足りないところだけ個別に書く」という、CPU側のSIMDで見たのと同じ構図がここにもある（第4.6節）。層の厚さと性能のトレードオフという意味では、まったく同じ話である。

## 9.7 占有率と行列演算ユニット

- **占有率（occupancy）**：1つの演算ユニットに同時に常駐できるworkgroup / invocationの数。レジスタ使用量と共有メモリ使用量で決まる。
- 「レジスタを増やして再利用を稼ぐ」（= CPU的な最適化）と「占有率を保ってレイテンシを隠す」がトレードオフになる。第10.3節でこの綱引きを実際に体験する。
- 行列演算ユニット：NVIDIA Tensor Core、Appleの `simdgroup_matrix`、Vulkanの `VK_KHR_cooperative_matrix`、WGSLのsubgroup matrix提案。
  - 「subgroup全体で1つの小行列積を実行する」という抽象。第8章で見たAMX / SME / IMEと同じ発想が、単位を「1スレッド」から「subgroup」に変えてここにも現れている。第8.7節の比較表に、GPU側の行を書き足すつもりで読むとよい。実際に使うのは第10.6節（Metalの `simdgroup_matrix`）と第10.7節（Vulkanのcooperative matrix）である。
