# GPUを使った行列乗算

第9章の語彙を使って、GPUで行列乗算を書きます。構成は第6章と同じ考え方です。最適化の段階（10.1節から10.3節）を先に1度だけ説明し、それを4つのAPIで書き分けます（10.4節から10.7節）。同じアルゴリズムを4回説明するのは冗長なので、10.4節以降はホスト側の骨格とシェーダ言語の差分に絞ります。

コードは`code/gpu/{opencl,webgpu,metal,vulkan}/`にあります。4つの言語のカーネルは、構造も変数名もできるだけそろえて、並べて読めるようにしました。バッファの並びも共通で、`a`（`l × m`）、`b`（`m × n`）、`c`（`l × n`）、それに大きさ`l`、`m`、`n`です。第5章からの約束通り、大きさは正方に限らず、端数も扱います。

### 検証と測定について

検証の状況を表10-1にまとめます。

<p class="table-caption">表10-1：各APIでの検証の状況</p>

| API | 本書での検証 | 性能の測定 |
| --- | --- | --- |
| OpenCL | PoCL（CPUで動くOpenCLの実装）で正当性を確認 | Radeonで要実測 |
| WebGPU | Deno（`deno run --unstable-webgpu`）とlavapipeで正当性を確認 | M4 ProとRadeon（ブラウザ）で要実測 |
| Metal | `simdgroup_matrix`版の論理をC++の模型で確認。ビルドと実行は要確認 | M4 Proで要実測 |
| Vulkan | lavapipe（MesaのソフトウェアによるVulkanの実装）で正当性を確認。APIの使い方は検証レイヤで確認 | Radeonで要実測 |

執筆に使った仮想マシンにはGPUがありません。それでも、CPUの上で動くソフトウェアの実装を使えば、GPU向けのコードを実際に走らせて、結果が正しいかは確かめられます。OpenCLにはPoCL、Vulkanにはlavapipeがあり、WebGPUはDenoの実装（中身はwgpu）がlavapipeの上で動きました。すべてのカーネルが、第5.2.1節と同じ検証（小さい整数の入力でビット単位の一致、端数の出る大きさを含む）を通っています。ただし、CPUの上のソフトウェアの実装なので、性能の数値には意味がありません。本文には載せません。

性能は実機で測ります。測定機はAPIごとに違うので、**API同士でGFLOP/sを直接比べることはできません**。比べられるのは、同じマシンの上での「素朴な版からタイリング、レジスタタイリング」という改善の幅です。10.8節の比較表でも、数値は並べません。

## 10.1 素朴なカーネル

1つのinvocationが`C`の1要素を担当します。WGSLで書くとこうです（`code/gpu/webgpu/naive.wgsl`）。

```wgsl
{{#include ../../code/gpu/webgpu/naive.wgsl:kernel}}
```

第9.2節のベクトル加算と同じく、CPUの三重ループの外側2つ（`i`と`j`）がdispatchの2次元に移り、いちばん内側の`k`のループだけがシェーダの中に残っています。workgroupは16 × 16で、dispatchの大きさは`(⌈n/16⌉, ⌈l/16⌉)`です。

第9.4節の語彙で、何が悪いかを見ておきます。

- `a[row * m + k]`は、subgroupの中のinvocationがほぼ同じ値を読みます（同じ行なら同じアドレス）。ブロードキャストになるので、それほど悪くありません。
- `b[k * n + col]`は、`col`について連続なので、coalesceします。row-majorなら、これも意外と悪くありません。第5.3節で「`B`を列方向に読むと遅い」と書いたCPUの素朴な実装とは、そこが違います。GPUでは、隣のinvocationが隣の列を担当するので、「`B`の行を横に読む」ことになるのです。
- それでも、`A`と`B`をdeviceのメモリから`m`回ずつ読んでいます。積和1回に8バイトで、演算強度は0.25 FLOP/byteです。第5.3節の素朴なCPUの実装と同じです。

GPUは演算器が多いぶん、ルーフライン（第1.5節）の屋根が高く、傾きの部分が長くなります。つまり、演算強度が低いとCPU以上にメモリ律速に落ちやすいのです。キャッシュがある程度は助けてくれますが、次の2つの段階で、値の再利用を明示的に書きます。

## 10.2 workgroup共有メモリによるタイリング

第5.5節の「値の再利用」を、GPUの階層に写します。workgroup共有メモリが、CPUのL1キャッシュ（に置いたパネル）の役です。

```wgsl
{{#include ../../code/gpu/webgpu/tiled.wgsl:kernel}}
```

16 × 16のworkgroupが、`C`の16 × 16を担当します。`k`方向を16ずつ進めながら、各invocationが`A`と`B`の1要素ずつを共有メモリ`As`、`Bs`に運び、barrierで全員がそろうのを待ってから、共有メモリの上で16回の積和をします。deviceのメモリから読んだ値は、共有メモリの上で16回使われます。演算強度は16倍の4 FLOP/byteになります。

barrierの位置には意味があります。1つ目の`workgroupBarrier()`は「全員がタイルを運び終わるまで、誰も計算を始めない」、2つ目は「全員が計算に使い終わるまで、誰も次のタイルで上書きしない」ためのものです。2つ目を忘れると、速いinvocationが次の反復の書き込みで、遅いinvocationがまだ読んでいる値を上書きしてしまいます。そして、barrierは制御フローが割れた状態で到達してはいけません（第9.5節）。そのため、10.1節のように範囲外のinvocationを`return`で早々に帰すことはできません。範囲外の要素は0で埋めて全員でループを回し、最後の書き込みだけを`if`で守っています。

### バンクコンフリクトは起きるか

第9.4節で、共有メモリの同じバンクへの同時アクセスは直列になると書きました。このカーネルではどうでしょうか。

内側のループで、`As[ty][k]`は同じ行（同じ`ty`）のinvocationがすべて同じアドレスを読みます。同じアドレスはブロードキャストされるので、衝突しません。`Bs[k][tx]`は、隣り合うinvocationが隣り合う要素を読むので、別々のバンクに当たります。つまり、この素直な置き方では衝突は起きません。

衝突が起きるのは、タイルを転置して置き、列方向に読む場合です。たとえば`A`のタイルを`As[k][ty]`の形で置いて`k`について読むと、隣り合うinvocationのアドレスは16要素ずつ離れ、32個のバンクのうち2個にしか当たりません。この場合の定番の対策が、1行の幅を`TILE + 1`にするパディングです（`As[TILE][TILE + 1]`）。1行ごとにバンクが1つずつずれるので、列方向に読んでも別々のバンクに当たります。本書のカーネルは、次の10.3節も含めて、転置せずに衝突を避ける置き方にしています。

## 10.3 1 invocation複数出力（レジスタタイリング）

第5.6節の`mr × nr`のマイクロカーネルに相当する段階です。1つのinvocationが`C`の`TM × TN`個を担当し、アキュムレータをレジスタに置きます。

```wgsl
{{#include ../../code/gpu/webgpu/regtile.wgsl:kernel}}
```

16 × 16のworkgroupが、`C`の64 × 64（`BM × BN`）を担当し、1つのinvocationが4 × 4（`TM × TN`）個を持ちます。`k`を1つ進めるごとに、共有メモリから`A`の4要素と`B`の4要素を読み、16回の積和をします。第5.5.1節の外積の形そのもので、第6章のCPUのマイクロカーネルと同じことを、1つのinvocationの中でやっています。

受け持つ要素は、4 × 4の塊ではなく、16おきに散らしました。図10-1を見てください。

<figure>
<img src="../images/ch10-regtile.svg" alt="図10-1：レジスタタイリングで1つのinvocationが受け持つ要素。行と列を16おきにすると、共有メモリの読み出しとCへの書き込みが、隣り合うinvocationで隣り合うアドレスになる">
<figcaption>図10-1：レジスタタイリングで1つのinvocationが受け持つ要素。行と列を16おきにすると、共有メモリの読み出しとCへの書き込みが、隣り合うinvocationで隣り合うアドレスになる</figcaption>
</figure>

4 × 4の塊で受け持つ（行`4ty + i`、列`4tx + j`）ほうが素直に見えますが、そうすると隣り合うinvocationが読む`Bs`の列が4つずつ離れ、`C`に書くアドレスも4要素ずつ離れます。16おきにすれば、どちらも隣り合うアドレスになり、バンクコンフリクトもcoalescingの崩れも避けられます。

段階ごとの数字を、表10-2にまとめます。

<p class="table-caption">表10-2：段階ごとの演算強度と共有メモリの読み出し</p>

| 段階 | deviceのメモリからの演算強度 | 積和1回あたりの共有メモリの読み出し | アキュムレータ（1 invocation） |
| --- | --- | --- | --- |
| 10.1 素朴 | 0.25 FLOP/byte | なし | 1 |
| 10.2 タイリング（16 × 16） | 4 FLOP/byte | 2回 | 1 |
| 10.3 レジスタタイリング（4 × 4） | 16 FLOP/byte | 0.5回 | 16 |

deviceのメモリの演算強度は、workgroupが受け持つブロックの大きさで決まり、共有メモリからの読み出しの回数は、invocationが受け持つ`TM × TN`で決まります。第5.5節の再利用の階層が、deviceのメモリ、共有メモリ、レジスタの3段になって現れています。

さらに進めるなら、`float4`（WGSLの`vec4<f32>`）でロードして4要素をまとめて扱う、共有メモリへの書き込みと計算を2組のバッファで交互に重ねる（ダブルバッファリング）、といった手があります。本書のカーネルはここで止めます。

### occupancyとのトレードオフ

`TM × TN`を大きくすれば、再利用が増えます。CPUなら「アキュムレータは多いほどよい（レジスタが尽きるまで）」でした（第6.4.1節）。GPUではそうとは限りません。表10-3に、`TM = TN`を変えたときの数字を並べます（workgroupは16 × 16のまま）。

<p class="table-caption">表10-3：<code>TM × TN</code>とアキュムレータ、共有メモリの読み出し</p>

| `TM × TN` | アキュムレータ | 積和1回あたりの共有メモリの読み出し | workgroupのブロック | `n = 1024`でのworkgroupの数 |
| --- | --- | --- | --- | --- |
| 1 × 1 | 1 | 2回 | 16 × 16 | 4096 |
| 2 × 2 | 4 | 1回 | 32 × 32 | 1024 |
| 4 × 4 | 16 | 0.5回 | 64 × 64 | 256 |
| 8 × 8 | 64 | 0.25回 | 128 × 128 | 64 |

`TM × TN`を増やすと、1つのinvocationが使うレジスタが増えます。レジスタファイルは演算ユニットの上の全invocationで分け合うので、同時に常駐できるworkgroupの数が減ります。occupancyが下がり、メモリの待ちを隠すための「別のsubgroup」が足りなくなります（第9.7節）。そのうえ、表の右端の列の通り、workgroupの数そのものも減ります。8 × 8では`n = 1024`でも64個しかなく、演算ユニットが数十個あるGPUでは、全体に行き渡るかどうかという数になります。

つまりGPUでは、`TM × TN`に途中の最適点があります。CPUでは「レジスタが尽きるまで増やす」が正解でしたが、GPUでは再利用とoccupancyのトレードオフになります。この違いが、CPUとGPUの設計思想の違い（レイテンシを減らすか、隠すか）を最もよく表しています。

> **[要実測]** 実機で`TM × TN`を2 × 2、4 × 4、8 × 8と変えて測り、表10-3に性能を足す。カーネルの`TM`、`TN`、`BM`、`BN`を書き換えれば試せる（workgroupは16 × 16のまま、`BM = 16 × TM`）。シェーダのコンパイラが報告するレジスタの使用量も併せて載せたい（Metalならパイプラインの`maxTotalThreadsPerThreadgroup`、Radeonなら`RGA`などで見られる）。

ここまでで、教科書的なGPUの行列乗算はひと通りそろいました。以降は、APIごとの書き方の話です。

## 10.4 OpenCL

ホストのAPIが素のCで、第9.6節の5つの段階がそのまま見えるので、最初に置きます。カーネル（`code/gpu/opencl/matmul.cl`）はWGSL版とほぼ同じなので、タイリング版だけ示します。

```c
{{#include ../../code/gpu/opencl/matmul.cl:tiled}}
```

WGSLとの違いは、表記だけです。

- `__kernel`でカーネル、`__global`でdeviceのメモリ、`__local`でworkgroup共有メモリを表します。第9.3節で注意した通り、OpenCLの`__local`は「workgroup共有メモリ」で、CUDAの「local memory」（invocation専用）とは逆の意味です。
- 自分の番号は`get_global_id(0)`、`get_local_id(0)`のように関数で訊きます。
- barrierは`barrier(CLK_LOCAL_MEM_FENCE)`です。
- `reqd_work_group_size(16, 16, 1)`で、workgroupの大きさがこの値でなければならないことをコンパイラに伝えています。WGSLの`@workgroup_size`と違って、OpenCLではworkgroupの大きさはホストが実行時に決めるのが基本で、この属性は任意です。

ホスト側（`code/gpu/opencl/matmul_cl.c`）は、準備の部分がこうなります。

```c
{{#include ../../code/gpu/opencl/matmul_cl.c:setup}}
```

プラットフォームとデバイスを選び、コンテキストとキューを作り、カーネルのソースを実行時にコンパイルします。キューを作るときに`CL_QUEUE_PROFILING_ENABLE`を指定しておくと、dispatchごとのイベントからGPU側の開始時刻と終了時刻が取れます（付録B.6）。実行の部分はこうです。

```c
{{#include ../../code/gpu/opencl/matmul_cl.c:run}}
```

`clCreateBuffer`に`CL_MEM_COPY_HOST_PTR`を付けて、確保と同時にホストのデータを写しています。`clEnqueueNDRangeKernel`の大域の大きさは「invocationの総数」で指定するので、workgroupの数×16になります（WebGPUやMetalはworkgroupの数で指定します）。最後の`clEnqueueReadBuffer`の第3引数`CL_TRUE`は「読み終わるまで戻らない」の意味で、これが第5段階の完了待ちを兼ねています。

APIはOpenCL 1.2の範囲で書きました（`CL_TARGET_OPENCL_VERSION 120`）。OpenCLは3.0で1.2を事実上の基準に戻していて、1.2の範囲で書けば多くの実装で動きます。

OpenCLの現在の立ち位置は、「広く動くが、実装の質にばらつきがある」です。CPUでもGPUでもFPGAでも動くことは大きな価値ですが、ベンダーによって性能や対応する機能が違います。行列演算ユニットのような新しいハードウェアの機能へのアクセスも、他のAPIに比べて遅れています。

> **[要実測]** Radeonで`make bench-opencl`を走らせ、3つのカーネルのGFLOP/sを載せる。

## 10.5 WebGPU／WGSL

### 実行環境

WebGPUのホスト側を書く方法は、ブラウザ（JavaScript）、Rustのwgpu、C++のDawnなどいくつかあります。本書はJavaScriptで書きました（`code/gpu/webgpu/matmul.js`）。読者がいちばん追試しやすく、同じコードとWGSLがApple GPUでもRadeonでも動くからです。**同じWGSLのコードをM4 ProとRadeonの両方で走らせて比べられるのは、4つのAPIの中でWebGPUだけです**。

同じ`matmul.js`を、ブラウザからは`index.html`で、ブラウザの外ではDenoで動かせるようにしました。

```sh
cd code/gpu/webgpu
python3 -m http.server 8000          # ブラウザで http://localhost:8000/ を開く
deno run --unstable-webgpu --allow-read deno_main.js 256 512   # あるいは Deno で
```

本書の正当性の検証は、Denoの方法で、lavapipeの上で行いました。DenoのWebGPUの実装はwgpuなので、ここでもWGSLはnagaで各プラットフォームのシェーダ言語に変換されています（第9.6.1節）。

### ホスト側

第9.6節の5つの段階が、そのまま並びます。

```js
{{#include ../../code/gpu/webgpu/matmul.js:device}}
```

```js
{{#include ../../code/gpu/webgpu/matmul.js:buffers}}
```

```js
{{#include ../../code/gpu/webgpu/matmul.js:pipeline}}
```

```js
{{#include ../../code/gpu/webgpu/matmul.js:dispatch}}
```

いくつか注意点があります。

- 読み戻しには、別のバッファが要ります。`MAP_READ`（CPUから読める）という用途は`COPY_DST`としか組み合わせられず、`STORAGE`（シェーダから書ける）と同時には付けられません。そこで、計算結果を`copyBufferToBuffer`で読み戻し用のバッファに写してから、`mapAsync`で読みます。
- `layout: "auto"`で、バインディングのレイアウトをシェーダから推論させています。第10.7節のVulkanでは、これを全部手で書くことになります。
- `queue.submit`は非同期で、`onSubmittedWorkDone()`が完了を待つための`Promise`です。
- 計測には`timestamp-query`というオプショナルな機能を使いました。計算のパスの開始と終了にGPU側の時刻を書き込ませ、それを読み戻します。この機能がない環境では、ホスト側の時計で`submit`から完了までを測るので、起動のオーバーヘッドが混ざります。同じパスの中で`dispatch`を10回繰り返しているのは、そのオーバーヘッドを薄めるためです。

### WGSLの制約

10.1節から10.3節のカーネルはWGSLで書いたので、WGSLの書き味はすでに見ました。気になる点を挙げておきます。

- ポインタが弱く、配列の途中を指すポインタを作って関数に渡す、といったことができません。本書の`load_a`のように、配列と添字で書くことになります。
- `@workgroup_size`はコンパイル時の定数です。パイプラインを作るときに値を差し込める`override`という仕組みで、ある程度は緩和できます。
- 行列型（`mat4x4<f32>`など）はありますが、4 × 4までの小さなものです。行列演算ユニットを使う仕組み（subgroup matrix）は、まだ実験的な段階です（第9.6.1節）。
- 配列の範囲外の読み書きは、未定義動作にはなりません。実装が範囲内に収める（あるいは0を返す）ことが決められていて、安全と引き換えに添字の検査が入ることがあります。

> **[要実測]** M4 Pro（macOSのブラウザ）とRadeon（Linuxのブラウザ）で`index.html`を開いて測り、3つのカーネルのGFLOP/sを並べる。同じWGSLがどちらのマシンでも動くことを示すのがこの節の目的なので、ブラウザとOSのバージョンも併記する。10.6節のMetal、10.7節のVulkanの数値と比べ、WebGPUの層を通すことでどれだけ失うかも見たい。

## 10.6 Metal／MSL

MSL（Metal Shading Language）はC++をもとにした言語です。タイリング版はこうなります（`code/gpu/metal/matmul.metal`）。

```metal
{{#include ../../code/gpu/metal/matmul.metal:tiled}}
```

- `kernel void`でカーネル、`device`でdeviceのメモリ、`threadgroup`でworkgroup共有メモリを表します。
- 自分の番号は、`[[thread_position_in_grid]]`のような属性の付いた引数で受け取ります。
- barrierは`threadgroup_barrier(mem_flags::mem_threadgroup)`です。

ホスト側はObjective-Cで書きました（`code/gpu/metal/main.m`）。

```objc
{{#include ../../code/gpu/metal/main.m:run}}
```

4つのAPIの中で、ホスト側がいちばん短くなりました（10.8節）。バッファの確保と同時にデータを渡し、エンコーダに引数を並べ、`dispatchThreadgroups`で起動し、`waitUntilCompleted`で待つだけです。

### simdgroup_matrix

Metalには、第9.7節で触れた行列演算ユニットにアクセスする`simdgroup_matrix`があります。`simdgroup_float8x8`は8 × 8の`f32`の行列で、その要素はSIMD-groupの32スレッドのレジスタに分散して置かれます。`simdgroup_load`、`simdgroup_multiply_accumulate`、`simdgroup_store`は、SIMD-groupの全スレッドがそろって呼ぶ集団の操作です。

```metal
{{#include ../../code/gpu/metal/matmul.metal:simd}}
```

SIMD-group 1つが`C`の16 × 16を、8 × 8の行列2 × 2枚で持ちます。構造は第8章のSMEのカーネル（ZAのタイル4枚を2 × 2に並べた）とそっくりです。違いは、SMEでは1スレッドがタイルを持っていたのに対し、ここでは32スレッドが1つの行列を分け持つことです。個々のスレッドから見ると、自分が行列のどの要素を持っているかは見えません（見る必要もありません）。

この版は、`l`と`n`が32の倍数、`m`が8の倍数であることを仮定しています。`simdgroup_load`は矩形をまるごと読むので、端数を扱うには、パッキングのときの0埋め（第5.9節）のような工夫が要ります。

執筆環境ではMetalを動かせないので、この版の論理だけは別の方法で確かめました。`simdgroup_matrix`の操作は、SIMD-groupの全スレッドがそろって呼ぶので、SIMD-groupごとに1回呼べば模擬できます。`code/gpu/metal/emul/`に、`<metal_stdlib>`の代わりに、MSLをC++として読ませるための最小限の定義と、`simdgroup_load`などを8 × 8の行優先の行列の操作として書いたものを置き、カーネルをthreadgroupとSIMD-groupごとに1回ずつ呼んで参照実装と比べました（`make check-gpu`）。これで確かめられるのは、筆者のMSLの仕様の読み方の上での論理だけです。barrierを使う他の3つのカーネルはこの方法では模擬できませんが、同じ論理をWGSL、OpenCL C、GLSLで検証しています。

> **[要確認・要実測]** M4 Pro（macOS）で`make bench-metal`を走らせ、ビルドが通ること、4つのカーネルが検証を通ることを確かめ、GFLOP/sを載せる。`simd`版とレジスタタイリング版の比較が、この節の見どころになる。

### ユニファイドメモリについて

Apple Siliconのユニファイドメモリでは、CPUとGPUが同じ物理メモリを見ます。本書のホスト側は、`MTLResourceStorageModeShared`のバッファをCPUとGPUの両方から使っていて、他の3つのAPIのような明示的なコピーがありません。ただし、2つのことを併せて書いておきます。

**「転送が要らない」は「何も考えなくてよい」ではありません**。Metalのバッファには保存モードがあり（`shared`、`private`、`managed`、`memoryless`）、どれを選ぶかで可視性の扱いが変わります。`managed`では、CPU側の変更を`didModifyRange:`で、GPU側の変更を`synchronizeResource:`で明示的に反映させる必要があります。Apple Siliconの`shared`のバッファでは、ハードウェアが一貫性を保ってくれると筆者は理解していますが、確信はありません。本書では「コマンドバッファの完了を待ってから読む」という安全な作法で統一しました。少なくともGPUの書き込みがいつ見えるかは完了待ちで決まるので、計測にも検証にも支障はありません。

**Metalだからユニファイドメモリなのではありません**。Metalが登場した当時のMacには、IntelのCPUにAMDのディスクリートGPUという構成があり、そこではGPUが別のメモリを持っていて、`managed`モードが必要でした。ユニファイドメモリなのはApple Siliconだからであって、APIの性質ではありません。M4 Proで測った数字を「Metalは転送が要らないから速い」と一般化してはいけません。

この違いは計測にも関わります。付録B.6で、転送時間を計測に含めるかを明記すると書きました。ユニファイドメモリのマシンでは「含めても小さい」のに対し、ディスクリートGPUでは「PCIe越しの往復が支配的」になりえます。本書はどのAPIでもカーネルの実行時間だけを測っていますが、アプリケーションとして使うときに意味を持つのは、転送も含めた時間のほうです。

## 10.7 Vulkan／SPIR-V

### ホスト側

Vulkanのホスト側は、とにかく長くなります。インスタンスの作成、物理デバイスの選択、論理デバイスとキュー、バッファとデバイスメモリ（メモリの種類の選択を含む）、ディスクリプタセットのレイアウトとプールとセット、シェーダモジュール、パイプラインレイアウト、コンピュートパイプライン、コマンドバッファへの記録、投入、フェンスでの待ち合わせ。本書の`code/gpu/vulkan/matmul_vk.c`では、同じことをするのに、Metalの5倍近い行数になりました（10.8節）。全体は載せず、要点だけを示します。

1つ目は、メモリの種類を自分で選ぶことです。

```c
{{#include ../../code/gpu/vulkan/matmul_vk.c:memtype}}
```

```c
{{#include ../../code/gpu/vulkan/matmul_vk.c:buffers}}
```

計算に使うバッファは`DEVICE_LOCAL`（GPUに近いメモリ）に置き、ホストとのやりとりは`HOST_VISIBLE`（CPUから見える）な別のバッファを経由してコピーします。ディスクリートGPUでは、この2つは物理的に別のメモリです。ユニファイドメモリやlavapipeでは同じメモリなのでコピーは無駄になりますが、Vulkanはその判断もプログラマに任せます。10.6節のMetalが1つのバッファで済ませていたことを、ここでは明示的に書くことになります。

2つ目は、バインディングのレイアウトを全部手で書くことです。WebGPUの`layout: "auto"`に相当するものはありません。

```c
{{#include ../../code/gpu/vulkan/matmul_vk.c:layout}}
```

大きさ`l`、`m`、`n`は、バッファではなく**push constant**で渡しました。コマンドバッファに直接埋め込める小さな定数で、uniform bufferを1つ作るより手軽です。

3つ目は、コマンドバッファの記録です。

```c
{{#include ../../code/gpu/vulkan/matmul_vk.c:record}}
```

コピーとdispatchのあいだに`vkCmdPipelineBarrier`を挟んでいます。シェーダの中の`barrier()`とは別物で、「前のコマンドの書き込みが、次のコマンドから見えるようになるまで待つ」という、コマンドの間の同期です。Vulkanは、コマンドバッファの中のコマンドの順序や可視性を、何も書かなければ保証しません。これも、他のAPIがドライバの中でやっていることを、プログラマに任せている部分です。

こういう書き漏らしは、ソフトウェアの実装では動いてしまい、実機で初めて問題が表に出ることがあります。本書では、Khronosの検証レイヤ（`VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`）を有効にして走らせ、警告が1つも出ないことを確かめました。Vulkanのコードを書くときは、検証レイヤを常に有効にしておくのが定石です。

### シェーダ

シェーダはGLSLで書き、`glslangValidator`でSPIR-Vにコンパイルしました（`code/gpu/vulkan/*.comp`）。

```glsl
{{#include ../../code/gpu/vulkan/naive.comp:kernel}}
```

`layout(std430, binding = 0) buffer`でstorage buffer、`shared`でworkgroup共有メモリ、`layout(local_size_x = 16, local_size_y = 16) in;`でworkgroupの大きさ、`barrier()`でworkgroupのbarrierを表します。GLSLはもともとOpenGLのグラフィックス用の言語で、計算用の機能は後から足されたものです。HLSL（Direct3Dの言語。`dxc`でSPIR-Vにもコンパイルできる）や、新しい言語のSlangも、SPIR-Vを出力できます。Vulkanは中間表現のSPIR-Vを受け取るので、シェーダ言語は選べるのです。

### cooperative matrix

`VK_KHR_cooperative_matrix`は、Metalの`simdgroup_matrix`と同じ「subgroup全体で小さな行列積をする」抽象のVulkan版です。GLSLでは`coopmat`型で書きます（`code/gpu/vulkan/coopmat.comp`）。

```glsl
{{#include ../../code/gpu/vulkan/coopmat.comp:kernel}}
```

`coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>`は、「subgroup全体で持つ、16 × 16の`f16`の行列で、積の左側に使うもの」という型です。行列の用途（`A`、`B`、アキュムレータ）が型に含まれているのは、用途によってレジスタへの要素の配り方が違う実装があるためです。`A`と`B`を`f16`にしたのは、多くのGPUの行列演算ユニットが`f16`や`bf16`の入力に`f32`の累算という組み合わせで作られているからです（第7章の低精度の命令と同じ構図です）。どの型と大きさの組み合わせが使えるかは、`vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`で実行時に問い合わせることになっています。

lavapipeはこの拡張を持たないので、本書ではコンパイルと`spirv-val`による検証までです。ホスト側も、`f16`への変換と、拡張を有効にしたデバイスの作成が要るので、`matmul_vk.c`とは別に書く必要があります。

> **[要実測]** Radeonで`make bench-vulkan`を走らせ、3つのカーネルのGFLOP/sを載せる。RDNA3以降なら`VK_KHR_cooperative_matrix`が使えるはずなので、coopmat版のホスト側を書いて比べる（Metalの`simd`版と対になる）。

## 10.8 比較と考察

4つのAPIの性質を表10-4にまとめます。GFLOP/sは、測定機が違うので載せません。

<p class="table-caption">表10-4：4つのAPIの比較</p>

| | OpenCL | WebGPU | Metal | Vulkan |
| --- | --- | --- | --- | --- |
| ホスト側の行数（5つの段階） | 68 | 71 | 44 | 205 |
| ホストの言語 | C | JavaScript | Objective-C | C |
| シェーダ言語 | OpenCL C | WGSL | MSL（C++） | GLSL、HLSL、Slang |
| 動く範囲 | 広い（品質にばらつき） | ブラウザとネイティブ | Appleのみ | 広い |
| 行列演算ユニット | なし | 実験的（subgroup matrix） | `simdgroup_matrix` | `VK_KHR_cooperative_matrix` |
| 追試のしやすさ | 中 | 高 | 高（Macがあれば） | 低 |
| 本書での測定機 | Radeon | M4 ProとRadeon | M4 Pro | Radeon |

ホスト側の行数は、第9.6節の5つの段階（デバイスの準備からGPU側の時間の計測まで）にあたる関数の、空行とコメントを除いた行数です。検証と計測の繰り返しの部分は含みません。Vulkanが突出しているのは、他のAPIがドライバの中で決めていること（メモリの種類、レイアウト、コマンドの間の同期）を、すべてプログラマに任せているからです。その代わり、何が起きるかをすべて自分で制御できます。

### ベンダーのライブラリとの差

本書のカーネルは、教科書的な3段階で止めています。ベンダーの行列演算ライブラリ（cuBLAS、MPS、rocBLASなど）との差は、次のようなところから生まれます。第6.7節のCPUの場合と、ほとんど同じ項目が並びます。

- 行列の大きさやアーキテクチャごとに、ブロックの大きさ（`BM`、`BN`、`BK`、`TM`、`TN`）を自動で調整している。
- 行列演算ユニットを前提に、専用のデータの並べ方をしている。
- deviceのメモリから共有メモリへの非同期のコピーと、ダブルバッファリングで、ロードと演算を重ねている。
- アセンブリのレベルで命令の並びを調整している。

### 第II部と第III部を通して

CPUでもGPUでも、やっていることは同じでした。**メモリ階層の各段で、読んだ値を何回使い回すか**です。CPUでは、レジスタ、L1、L2、主記憶の各段にブロックを置きました（第5.5節）。GPUでは、レジスタ、workgroup共有メモリ、deviceのメモリの各段にブロックを置きました。行列アクセラレータ（第8章）とGPUの行列演算ユニット（10.6節、10.7節）は、その階層のいちばん内側に、もう1段を足したものでした。

命令セットの違い（第2章から第4章）や実行モデルの違い（第9章）は、この同じ問題の解き方の違いにすぎません。空間方向に並んだ演算器を使い切るために、独立な演算を十分に用意し、そこへ材料を遅れずに運ぶ。第1章で置いた座標軸は、最後までそのまま使えました。

## 10.9 まとめ

- GPUの行列乗算も、素朴な版、workgroup共有メモリのタイリング、レジスタタイリングの3段階で、deviceのメモリ、共有メモリ、レジスタの各段の再利用を増やしていきます。
- 範囲外のinvocationも含めて全員でbarrierに到達させること、barrierを2つ置くことが、タイリングの要点です。
- バンクコンフリクトとcoalescingは、invocationにどの要素を受け持たせるかで避けられます。本書のカーネルは、受け持ちを16おきに散らしました。
- GPUでは、1 invocationの受け持ちを増やすとoccupancyが下がるので、CPUと違って途中に最適点があります。
- 4つのAPIは、同じ5つの段階を違う書き方で表します。ホスト側の長さは、ドライバに任せる範囲の広さで決まります。Metalの`simdgroup_matrix`とVulkanのcooperative matrixは、subgroup単位の行列演算ユニットです。
- 本書のコードは、CPUの上のソフトウェアの実装（PoCL、lavapipe、Deno）で正当性まで確かめました。性能は実機での測定を待ちます。

次の第IV部では、ここまでに見てきたことを、プログラミング言語を設計する側から眺め直し、最後にSIMDの役割を考えます。
