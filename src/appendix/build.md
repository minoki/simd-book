# 付録A: ビルドと実行環境

本書のコードをビルドし、検証し、測るための環境をまとめます。ここに書いたコマンドは、特に断らない限り、執筆環境で実際に動かして確かめたものです。読者が追試するときの出発点として、そのまま載せます。

## A.1 執筆環境

### 自動検証環境

本文の検証と、「M4 Pro上の仮想マシン」として載せた測定は、次の環境で行いました。

- ホスト：Apple Silicon Mac（M4 Pro、14コア）
- ゲスト：Ubuntu 24.04（aarch64）を仮想マシンで実行
- ネイティブのコンパイラ：gcc 13.3.0、clang 21
- クロスコンパイラ：`x86_64-linux-gnu-gcc` 13.3.0、`riscv64-linux-gnu-gcc` 13.3.0、`aarch64-linux-gnu-gcc` 13
- エミュレータ：QEMU 8.2.2（ユーザーモード）
- Rust：rustc 1.98.1（第11章）
- GPU：GPUはありません。ソフトウェアの実装で正当性だけを確かめます（A.7節）

仮想マシンの性質について、本文で見つけたことを挙げておきます。

- 周波数は、依存する整数加算の連鎖で測ると約3.9 GHzでした（第6章の冒頭）。
- `i8mm`の機能ビットが見えませんが、命令は動きます（A.6節）。
- SMEは使えません（A.6節）。
- マルチスレッドのスケーリングは測れません。計算だけのカーネルを別々のプロセスで同時に走らせても、8本で1本あたりの性能が落ち始め、10本では半分以下になりました（第6.4.5節）。

### 実機

性能の数値のうち、本文で「要実測」としたものは、次の実機で測る予定です。

| マシン | 使える命令とAPI |
| --- | --- |
| Apple M4 Pro（macOS） | NEON（dotprod、bf16、i8mm）、SME／SME2、Metal、WebGPU（ブラウザ） |
| Intel Ice Lake | SSEからAVX-512、VNNI |
| AMD Zen 4 | SSEからAVX-512、VNNI、BF16 |
| SpacemiT K3 | RVV 1.0（X100コアはVLEN=256、A100コアはVLEN=1024）、SpacemiT IME（A100コアのみ） |
| AMD Radeon | OpenCL、Vulkan、WebGPU（ブラウザ） |
| Intel SDE | AMXなど、手元の実機にないx86の拡張（A.4節） |

## A.2 必要なパッケージ

Ubuntu 24.04（aarch64）で使ったパッケージです。

```sh
# ビルドとクロスコンパイル、QEMU
sudo apt install build-essential \
    gcc-x86-64-linux-gnu gcc-riscv64-linux-gnu gcc-aarch64-linux-gnu \
    qemu-user qemu-user-static
# 第6章：OpenBLAS との比較
sudo apt install libopenblas-dev
# 第9章・第10章：GPU のコードをソフトウェアの実装で検証する
sudo apt install glslang-tools spirv-tools libvulkan-dev vulkan-tools \
    vulkan-validationlayers mesa-vulkan-drivers \
    pocl-opencl-icd ocl-icd-opencl-dev opencl-headers clinfo
# WGSL の検証（Rust の cargo が必要）
cargo install naga-cli
```

これに加えて、次のものを使いました。

- clang：SMEのコード（第8.5節）と、Armの低精度のカーネル（第7.4節）に必要です。gcc 13はSMEに対応しておらず、配列で書いたアキュムレータをレジスタに置き切れない（第6.4.1節）ためです。執筆環境ではclang 21を使いました。
- Deno：WebGPUのJavaScriptのコードを、ブラウザの外で走らせるのに使います（A.7節）。公式に配布されている実行ファイルをそのまま置きました。
- 本の生成：mdbook 0.5.4。図の確認にはrsvg-convert（`librsvg2-bin`）と日本語フォント（`fonts-noto-cjk`）を使いました。

## A.3 ビルドと実行のコマンド

命令セットごとのビルドと実行の方法を、表A-1にまとめます。

| 対象 | ビルド | 実行 |
| --- | --- | --- |
| plain C | `gcc -std=c17 -O3` | そのまま |
| NEON | `clang -std=c17 -O3` | そのまま |
| NEON（dotprod、i8mm、bf16） | `clang -O3 -march=armv8.6-a` | そのまま（A.6節） |
| SVE | `aarch64-linux-gnu-gcc -O3 -march=armv8.2-a+sve -static` | `qemu-aarch64 -cpu max,sve512=on` |
| SME | `clang -O3 --target=aarch64-linux-gnu -march=armv9-a+sme -static` | `qemu-aarch64 -cpu max,sme512=on` |
| SME（macOS） | `clang -O2 -march=armv8-a+sme` | そのまま |
| x86 AVX2 | `x86_64-linux-gnu-gcc -O3 -mavx2 -mfma -static` | `qemu-x86_64 -cpu max` |
| x86 AVX-512 | `x86_64-linux-gnu-gcc -O3 -mavx512f -static` | QEMU 8.2では実行できない（A.4節） |
| x86 VNNI、BF16 | `-mavx512f -mavx512vnni -mavx512bf16` | 同上 |
| x86 AMX | `-mamx-tile -mamx-bf16` | 同上 |
| RVV | `riscv64-linux-gnu-gcc -O3 -march=rv64gcv -static` | `qemu-riscv64 -cpu rv64,v=true,vlen=256` |
| RVV（K3の実機） | K3の上で`gcc -O3 -march=rv64gcv` | `taskset -c <コア番号>` |
| SpacemiT IME | 同上（命令は`.insn`で埋め込む。第7.5節） | A100のコアに`taskset`。QEMUでは実行できない |

いくつか補足します。

- クロスビルドには`-static`を付けるのが簡単です。QEMUに共有ライブラリの場所を教える必要がなくなります。
- SVEとRVVは、ベクトル長を変えて同じバイナリを走らせ、ベクトル長に依存しない書き方ができているかを確かめます。SVEは`sve128=on`から`sve512=on`まで、SMEは`sme128=on`から`sme2048=on`まで、RVVは`vlen=128`から`vlen=1024`まで、それぞれ試しました。
- clangで`--target=aarch64-linux-gnu -static`を付けるのは、aarch64のホストでも、QEMUで走らせるバイナリをgccのクロスビルドと同じ形にそろえるためです。

### SpacemiT K3でコアを選ぶ（要確認）

K3はVLENの違う2種類のコアを積んでいます。狙ったコアで測るには、カーネルとスケジューラが2種類のコアをどう扱っているかを先に調べる必要があります。以下は出発点で、確認済みの手順ではありません。

```sh
lscpu                       # コアの構成を確かめる
cat /proc/cpuinfo           # コアごとの isa の文字列を見る
taskset -c 0 ./bench        # コア 0 に固定してみる
```

確かめたいことは次の通りです。

- `taskset`で狙ったコアに固定できるか。種類の違うコアが混在する構成では、スケジューラが勝手に移すことがあります。
- コアの番号とX100、A100の対応。`/proc/cpuinfo`の`isa`の文字列やVLENで区別できるか。
- プログラムの側で`__riscv_vsetvlmax_e32m1()`を印字し、**意図したコアで走っていることを毎回確かめる**。これがいちばん確実なので、本書のRVVとIMEのプログラムは、出力の先頭に必ずVLENかVLMAXを入れています。IMEのプログラムは、VLENが1024でなければ何もせずに終わります。
- IMEの命令をX100のコアで実行したときの挙動（不正命令になるはず）。

## A.4 Intel SDE

手元の実機にないx86の拡張は、Intel SDE（Software Development Emulator）で動かせます。QEMUと違い、新しい命令セットの拡張への追従が速いのが利点です。ただし、SDEはx86のホストでしか動きません。執筆環境はaarch64なので、本書ではSDEを使えていません。本文で「SDEで要確認」としたのは、次のバイナリです。

```sh
sde64 -icx -- ./bin/matmul_avx512    # 第6.3節：AVX-512 の f32 カーネル（Ice Lake として）
sde64 -spr -- ./bin/lowprec_x86      # 第7.2節・第7.3節：VNNI と BF16（Sapphire Rapids として）
sde64 -spr -- ./bin/amx_bf16         # 第8.3節：AMX
```

- AMXを使うプログラムは、Linuxでは`arch_prctl(ARCH_REQ_XCOMP_PERM, ...)`でOSに許可を求める必要があります（第8.3節）。SDEの上と実機とでこの要否が違うことがありうるので、SDEで動いたからといって実機で動くとは限りません。
- SDEは命令の意味を確かめるための道具で、性能の測定には使えません。

## A.5 QEMUで動くもの、動かないもの

QEMUが公式に対応を表明している範囲と、実際に実行できる命令の範囲は、必ずしも一致しません。以下は、執筆時点のQEMU 8.2.2で動いた、動かなかったという観測です。将来の版でも同じとは限らないので、これに依存した検証をしないでください。

| 命令 | 結果 |
| --- | --- |
| x86 SSE、AVX、AVX2、FMA | 動く |
| x86 AVX-512（Fを含むすべて） | SIGILL。`-cpu max,+avx512f`と指定しても「TCG doesn't support requested feature」と警告される |
| x86 AVX-512 VNNI（`VPDPBUSD`）、BF16（`VDPBF16PS`） | SIGILL |
| x86 AMX（`TILEZERO`すら） | SIGILL |
| aarch64 SVE、SVE2 | 動く。`sve128`から`sve512`で確認 |
| aarch64 SME、SME2 | 動く。`sme128`から`sme2048`で確認 |
| aarch64 i8mm（`SMMLA`）、bf16（`BFMMLA`） | 動く |
| RISC-V V 1.0 | 動く。`vlen=128`から`vlen=1024`で確認 |
| SpacemiT IME（`smt.vmadot`） | SIGILL（QEMUはこの拡張を知らない） |

QEMU 8.2の`-cpu max`は、`CPUID`でAVX2までを申告し、AVX-512のビットは立てません。つまり、CPUIDの申告と、実際に動く命令の範囲は、この点では一致しています。

QEMUで性能を測ってはいけません。QEMUは命令の意味を確かめる道具で、実行時間には何の意味もありません（付録B.4）。

## A.6 仮想マシンが機能を隠すことがある

執筆環境の仮想マシンでは、`/proc/cpuinfo`の`Features`に`i8mm`が現れず、`getauxval(AT_HWCAP2)`の対応するビットも0です。ところが`SMMLA`（`vmmlaq_s32`）はネイティブで正しく動きます（第4.8節、第7.4節）。ハイパーバイザが機能ビットを転送していないだけで、CPUには機能があるのです。機能ビットで分岐するディスパッチはこの環境では偽になるので、本書では`-march=armv8.6-a`で直接ビルドして測りました。

SMEは事情が違い、仮想マシンの中では使えません。`__arm_has_sme()`が偽を返し、実行もできません（第8章）。こちらは機能ビットだけでなく、機能そのものがゲストに見えていないようです。SMEの性能はmacOSの上で直接測る必要があります。

## A.7 CPUの上でGPUのコードを検証する

GPUのない執筆環境でも、第10章のコードは、CPUの上で動くソフトウェアの実装を使って走らせ、結果が正しいかを確かめました。

| API | 使った実装 | 確かめ方 |
| --- | --- | --- |
| Vulkan | lavapipe（Mesaのソフトウェアの実装。`mesa-vulkan-drivers`） | `matmul_vk`を実行。検証レイヤ（`VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`）で警告がないことも確認 |
| OpenCL | PoCL（`pocl-opencl-icd`） | `matmul_cl`を実行 |
| WebGPU | Deno（`deno run --unstable-webgpu`）。中身はwgpuで、lavapipeの上で動く | `deno_main.js`を実行。ブラウザ用と同じ`matmul.js`を使う |
| WGSL | naga（`naga-cli`） | 文法と型を検証 |
| Metal | なし | `simdgroup_matrix`版だけ、C++の模型で論理を確認（A.8節） |

lavapipeは`VK_KHR_cooperative_matrix`を持たないので、第10.7節のcooperative matrixのシェーダは、コンパイルと`spirv-val`による検証までです。どの実装もCPUの上で動くので、性能の数値には意味がありません。

## A.8 実行できない命令の論理を確かめる

x86のAVX-512、VNNI、BF16、AMX、SpacemiT IME、Metalの`simdgroup_matrix`は、執筆環境では実行できませんでした。そこで、カーネルが使う命令の意味を、仕様書の疑似コードの通りにCやC++で書いた**代用品**を用意し、カーネルをそれと組み合わせてネイティブで走らせる、という方法で論理だけを確かめました。

| 対象 | 代用品 | 使い方 |
| --- | --- | --- |
| x86（AVX-512、VNNI、BF16、AMX） | `code/lowprec/emul/immintrin.h` | `-I lowprec/emul`を付けると、`#include <immintrin.h>`がこれを拾う |
| SpacemiT IME | `code/lowprec/rvv_ime.c`の`vmadot_model` | `-DIME_SIMULATE`でインラインアセンブラの代わりに使う |
| Metal `simdgroup_matrix` | `code/gpu/metal/emul/metal_stdlib` | MSLをC++として読み、SIMD-groupごとに1回カーネルを呼ぶ |

本文のカーネルには一切手を入れず、ヘッダの差し替えやマクロだけで切り替えられるようにしました。この方法で確かめられるのは、パッキングのレイアウト、添字、補正項の計算といった論理の部分です。命令そのものの挙動は、「仕様書の疑似コードを筆者がこう読んだ」という前提の上にあるので、最終的には実機かSDEでの確認が要ります。実際、この方法で、第6.3節ではビルドしか確かめられなかったAVX-512の`f32`のカーネルの論理も確かめられました。

## A.9 リポジトリの構成とビルド

```text
code/
  common/    共通の計測のハーネスと参照実装（第5.2節、付録 B）
  vecadd/    第4章のベクトル加算と総和
  matmul/    第5章・第6章の行列乗算（framework.c と各命令セットのカーネル）
  lowprec/   第7章の低精度・行列命令（x86 の代用品は emul/）
  accel/     第8章の AMX と SME
  gpu/       第9章・第10章の OpenCL、WebGPU、Metal、Vulkan
```

### 正当性の検証（どの環境でも走る）

```sh
make check-native   # ネイティブで実行して参照実装と照合。x86・IME の代用品による検証もここ
make check-x86      # AVX2 を QEMU で照合。AVX-512、VNNI、BF16、AMX はビルドだけ
make check-arm      # SVE と SME を QEMU で照合（ベクトル長を変えて 2 通りずつ）
make check-riscv    # RVV を vlen=256 と vlen=512 で照合。IME はビルドだけ
make check-gpu      # WGSL の検証と、lavapipe、PoCL、Deno での照合、Metal の模型
make check          # 上記すべて
```

`check-gpu`は、naga、`glslangValidator`、Vulkanのヘッダ、OpenCLのヘッダ、Denoのうち、見つかったものだけを使います。見つからないものは、メッセージを出して飛ばします。

### 性能の測定（実機で走らせる）

```sh
make bench-neon     # aarch64 の実機（M4 Pro など）。第6章と第7.4節
make bench-sme      # SME を持つ実機（macOS の M4 など）。第8.5節
make bench-x86      # x86-64 の実機。CPU の持つ拡張だけを測る。第6.3節、第7.2節、第7.3節
make bench-rvv RVV_CORES="<X100 のコア> <A100 のコア>"   # K3。第6.6節
make bench-ime IME_CORE=<A100 のコア>                     # K3。第7.5節
make bench-metal    # macOS。第10.6節
make bench-opencl   # OpenCL が使えるマシン（Radeon など）。第10.4節
make bench-vulkan   # Vulkan が使えるマシン。第10.7節
make serve-webgpu   # ブラウザで WebGPU 版を開くための配信。第10.5節
make bench          # 上記を順に（使えないものは飛ばす）
```

計測する行列の大きさは`BENCH_SIZES`（既定は`256 512 1024 2048`）で変えられます。各ターゲットは、使えない命令セットやAPIを飛ばすので、どのマシンでも`make bench`が最後まで通ることを目指しています。出力の形式は付録B.4にまとめました。
