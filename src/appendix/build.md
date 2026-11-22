# 付録A：ビルドと実行環境

本書のコードのビルド、検証、測定に使った環境をまとめます。ここに載せたコマンドは、特に断らない限り、筆者の環境で実際に動かして確認したものです。読者が同じことを試すときの参考になるように、そのまま載せています。

## A.1 検証環境と測定環境

### 自動検証環境

クロスコンパイルとQEMUによる検証（`make check`）は、次の環境で行いました。本文に載せたM4 Proの測定値は、この仮想マシンではなく、ホストのmacOSで測ったものです（A.3節）。

- ホスト：Apple Silicon Mac（M4 Pro、14コア）
- ゲスト：Ubuntu 24.04（aarch64）を仮想マシンで実行
- ネイティブのコンパイラ：gcc 13.3.0、clang 21
- クロスコンパイラ：`x86_64-linux-gnu-gcc` 13.3.0、`riscv64-linux-gnu-gcc` 13.3.0、`aarch64-linux-gnu-gcc` 13
- エミュレータ：QEMU 8.2.2（ユーザーモード）
- Rust：rustc 1.98.1（第11章）
- GPU：ありません。ソフトウェア実装で正当性だけを確認します（A.7節）

この仮想マシンについて、分かったことを挙げておきます。

- SMEは使えません（A.6節）。
- マルチスレッドのスケーリングは測定できません。メモリにほとんどアクセスしないカーネルを別々のプロセスで同時に走らせても、8本で1本あたりの性能が下がり始め、10本では半分以下になりました（付録B.5）。
- 執筆の途中まで、`/proc/cpuinfo`と`getauxval(AT_HWCAP2)`に`i8mm`が出ませんでしたが、`SMMLA`は実行できました。ハイパーバイザが機能ビットを転送していなかったようです。その後の更新で、今は出るようになっています。

### 実機

性能の数値は、次の実機で測りました。

| マシン | 使える命令とAPI |
| --- | --- |
| Apple M4 Pro（macOS） | NEON（dotprod、bf16、i8mm）、SME／SME2、Metal、WebGPU（ブラウザ） |
| Intel Ice Lake | SSEからAVX-512、VNNI |
| AMD Zen 4 | SSEからAVX-512、VNNI、BF16 |
| SpacemiT K3 | RVV 1.0（X100コアはVLEN=256、A100コアはVLEN=1024）、SpacemiT IME（本書のカーネルはA100コア用） |
| AMD Radeon 780M（Ryzen 9 7940HS、Windows） | OpenCL、Vulkan、WebGPU（ブラウザ） |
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

- clang：SMEのコード（第8.5節）と、Armの低精度のカーネル（第7.4節）に必要です。gcc 13はSMEに対応していません。また、配列で書いたアキュムレータをレジスタに割り当てられません（第6.4.1節）。本書ではclang 21を使いました。
- Deno：WebGPUのJavaScriptのコードを、ブラウザ以外で実行するのに使います（A.7節）。公式に配布されている実行ファイルをそのまま使いました。
- 本の生成：mdbook 0.5.4。図の確認にはrsvg-convert（`librsvg2-bin`）と日本語フォント（`fonts-noto-cjk`）を使いました。

## A.3 ビルドと実行のコマンド

命令セットごとのビルドと実行の方法を、表A-1にまとめます。

<p class="table-caption">表A-1：命令セットごとのビルドと実行</p>

| 対象 | ビルド | 実行 |
| --- | --- | --- |
| plain C | `gcc -std=c17 -O3` | そのまま |
| NEON | `clang -std=c17 -O3` | そのまま |
| NEON（dotprod、i8mm、bf16） | `clang -O3 -march=armv8.6-a` | そのまま |
| SVE | `aarch64-linux-gnu-gcc -O3 -march=armv8.2-a+sve -static` | `qemu-aarch64 -cpu max,sve512=on` |
| SME | `clang -O3 --target=aarch64-linux-gnu -march=armv9-a+sme -static` | `qemu-aarch64 -cpu max,sme512=on` |
| SME（macOS） | `clang -O2 -march=armv8-a+sme` | そのまま |
| x86 AVX2 | `x86_64-linux-gnu-gcc -O3 -mavx2 -mfma -static` | `qemu-x86_64 -cpu max`。x86の実機ではそのまま |
| x86 AVX-512 | `x86_64-linux-gnu-gcc -O3 -mavx512f -static` | QEMU 8.2では実行できない。実機かSDE（A.4節） |
| x86 VNNI、BF16 | `-mavx512f -mavx512vnni -mavx512bf16` | 同上 |
| x86 AMX | `-mamx-tile -mamx-bf16` | SDE（A.4節） |
| RVV | `riscv64-linux-gnu-gcc -O3 -march=rv64gcv -static` | `qemu-riscv64 -cpu rv64,v=true,vlen=256` |
| RVV（K3の実機） | K3の上で`gcc -O3 -march=rv64gcv` | `taskset -c <コア番号>`。A100は下記の手順で |
| SpacemiT IME | 同上（命令は`.insn`で埋め込む。第7.5節） | A100のコアで。QEMUでは実行できない |

いくつか補足します。

- クロスビルドでは、`-static`を付けるのが簡単です。QEMUに共有ライブラリの場所を指定する必要がなくなります。
- SVEとRVVでは、ベクトル長を変えて同じバイナリを実行し、ベクトル長に依存しないコードになっていることを確認します。SVEは`sve128=on`から`sve512=on`まで、SMEは`sme128=on`から`sme2048=on`まで、RVVは`vlen=128`から`vlen=1024`まで、それぞれ試しました。
- clangで`--target=aarch64-linux-gnu -static`を付けるのは、aarch64のホストでも、QEMUで走らせるバイナリをgccのクロスビルドと同じ形にそろえるためです。

### SpacemiT K3でコアを選ぶ

K3（ボードはCom260 IFX、OSはBianbu 4.0.7）では、cpu 0〜7がX100、cpu 8〜15がA100です。`lscpu`には両方の`model name`が出ますが、`/proc/cpuinfo`にはX100の8コアしか出てきません。コンパイラはBianbuのgcc 15.2とclang 21.1.8、binutils 2.46を使いました。Bianbuのgccは、RVA23相当の拡張（Vを含む）を既定の`-march`としてビルドされていて、何も指定しなくてもV拡張が有効になります。clangも同様です。ただし、他の環境とそろえるために、本書では`-march=rv64gcv`を明示しています。

`taskset`だけでは、A100のコアを選べません。プロセスは最初、cpu 0〜7のマスクで動いていて、`taskset -c 8`は`Invalid argument`で失敗します。A100に移るには、`/proc/set_ai_thread`にプロセスIDを書き込みます。root権限は要りません。本書では、次のスクリプトを`on-a100`という名前で用意して使いました。

```sh
#!/bin/sh
# A100 コア（cpu 8〜15）で実行する
echo $$ > /proc/set_ai_thread && exec "$@"
```

書き込んだプロセスのマスクは8〜15に切り替わり、子プロセスにも引き継がれます。その後は`taskset`で個別のコアに固定できますが、今度はX100のコアを選べなくなります。

```sh
taskset -c 1 ./matmul_rvv 1024              # X100
./on-a100 taskset -c 9 ./matmul_rvv 1024    # A100
```

この書き込みはスレッド単位で作用します。スレッドが自分のスレッドID（`gettid()`）を書き込めば、そのスレッドだけがA100に移り、他のスレッドはX100に残ります。したがって、1つのプロセスで両方の種類のコアを使うこともできます。`make bench-rvv`と`make bench-ime`は、コア番号が8以上なら先に`/proc/set_ai_thread`に書き込むようにしてあります。

それでも、プログラムの中で`__riscv_vsetvlmax_e32m1()`の値を出力して、**意図したコアで動いていることを毎回確認する**のが確実です。本書のRVVとIMEのプログラムは、必ず出力の先頭にVLENかVLMAXを出力します。IMEのプログラムは、VLENが1024でなければ何もせずに終了します。X100でもIMEの命令は実行できますが、タイルの形が違うからです（第7.5節）。

### AMD Zen 4のマシン

x86の測定には、AMD Ryzen 9 7940HS（Zen 4、8コア16スレッド）のマシンを使いました。ノート向けのチップで、その上のHyper-Vの仮想マシンでUbuntu 24.04を動かしています。コンパイラはgcc 13.3.0です。x86のホストなので、`x86_64-linux-gnu-gcc`でビルドしたバイナリもQEMUなしで直接実行できます。`make check-x86`は、x86-64のホストではQEMUを使わずに実行します。

依存する整数加算の連鎖で測った周波数は、1コアで約5.14 GHz、8コアを同時に動かしても約5.0 GHzでした。測定では、すべて`taskset`で1つのコアに固定しています。仮想マシンなので、絶対値は参考程度に見てください。

### Intel Ice Lakeのマシン

Ice Lakeの測定には、Intel Core i5-1038NG7（4コア、2020年の13インチMacBook Pro）を使いました。OSはmacOS 26で、仮想マシンではありません。macOSの`gcc`はApple clangの別名で、本書ではApple clang 17でした。`make bench-x86`はそのまま動きます。依存する整数加算の連鎖で測った周波数は、1コアで約3.1 GHzでした（定格は2.0 GHz、ターボは最大3.8 GHz）。

macOSには`/proc/cpuinfo`がありません。CPUの機能は`sysctl`で調べます。

```sh
$ sysctl hw.optional | grep avx512           # OS が使えると判断した AVX-512 の機能
hw.optional.avx512f: 1
hw.optional.avx512cd: 1
hw.optional.avx512dq: 1
hw.optional.avx512bw: 1
hw.optional.avx512vl: 1
hw.optional.avx512ifma: 1
hw.optional.avx512vbmi: 1
$ sysctl machdep.cpu.leaf7_features          # CPUID leaf 7 のビットを名前にしたもの
machdep.cpu.leaf7_features: RDWRFSGS TSC_THREAD_OFFSET SGX BMI1 AVX2 FDPEO SMEP BMI2 ERMS INVPCID FPU_CSDS AVX512F AVX512DQ RDSEED ADX SMAP AVX512IFMA CLFSOPT IPT AVX512CD SHA AVX512BW AVX512VL AVX512VBMI UMIP PKU GFNI VAES VPCLMULQDQ AVX512VNNI AVX512BITALG AVX512VPOPCNTDQ RDPID SGXLC FSREPMOV MDCLEAR IBRS STIBP L1DF ACAPMSR SSBD
```

`hw.optional`に出るのはAVX-512の一部の機能だけなので、VNNIなどは`machdep.cpu.leaf7_features`で確かめます。`make bench-x86`は、Linuxでは`/proc/cpuinfo`を、macOSでは`machdep.cpu.features`と`machdep.cpu.leaf7_features`を見て、CPUが持たない拡張のカーネルを飛ばします。ただし、`leaf7_features`には、Ice Lakeが持っているはずのAVX512VBMI2が出てきませんでした。名前の表にない機能は出てこないようです。

自分でCPUIDを読んで判定するときにも注意が必要です。macOSは、スレッドが最初にAVX-512の命令を実行するまで、XCR0のAVX-512のビットを立てません。最初の命令で例外が起きたところで、OSがそのスレッドのAVX-512の状態を保存するように切り替えて、命令を再実行します。そのため、Linuxでの定番の「CPUIDのビットとXGETBVでOSの対応を確かめる」方法では、使えるのに使えないと判定されることがあります。OSの対応は`hw.optional.avx512f`で確かめるのが確実です。

### Apple M4 Pro（macOS）

M4 Proの測定は、すべてmacOS 26の上で直接行いました。A.1節の仮想マシンのホストと同じマシンです。OpenMPを使うためにMacPortsのclang 22を入れ、`make bench CC=clang-mp-22`で走らせています。gccの値（第4.7.4節、第6.1節、第6.2節）は、MacPortsのgcc 15を入れて`make bench-neon CC=gcc-mp-15`で測りました。`CC`を使わないターゲット（SMEのカーネルや低精度のカーネルなど）は、Xcodeのclang（Apple LLVM 21）でビルドされます。

macOSでは、スレッドを特定のコアに固定する方法がありません。高性能コアと高効率コアのどちらに置くかはOSが決めるので、スレッド数が10（高性能コアの数）を超える結果は、その点を割り引いて見てください（第6.4.5節、第8.5節）。

## A.4 Intel SDE

手元の実機が対応していないx86の拡張は、Intel SDE（Software Development Emulator）で実行できます。QEMUと比べて、新しい命令セット拡張への対応が早いのが利点です。ただし、SDEはx86のホストでしか動きません。本書では、A.3節のZen 4のマシンでSDE 10.13.1を使いました。

```sh
sde64 -icx -- ./bin/matmul_avx512    # 第6.3節：AVX-512 の f32 カーネル（Ice Lake として）
sde64 -spr -- ./bin/lowprec_x86      # 第7.2節・第7.3節：VNNI と BF16（Sapphire Rapids として）
sde64 -spr -- ./bin/amx_bf16         # 第8.3節：AMX
```

3つとも参照実装との照合を通りました。Zen 4の実機で直接走らせた`matmul_avx512`と`lowprec_x86`の結果とも一致しています。

- SDEは、指定したCPUにない命令を実行しようとすると、その命令を表示して停止します。`lowprec_x86`は、引数を付けなければすべてのカーネルを検証するので、`-icx`（Ice LakeはBF16を持たない）では`vdpbf16ps`で停止します。`-f vnni`で対象を限定すれば、検証を通ります。
- AMXを使うプログラムは、Linuxでは`arch_prctl(ARCH_REQ_XCOMP_PERM, ...)`でOSに許可を求める必要があります（第8.3節）。SDEの上ではこの呼び出しが成功しました。同じバイナリをZen 4で直接走らせると、CPUがAMXを持たないので`Operation not supported`で失敗します。SDEの上と実機とではOSの挙動が違うので、SDEで動いても実機で動くとは限りません。
- SDEは命令の意味を確かめるためのもので、性能の測定には使えません。

## A.5 QEMUで動くもの、動かないもの

QEMUが公式に対応を表明している範囲と、実際に実行できる命令の範囲は、必ずしも一致しません。以下は、QEMU 8.2.2で試した結果です。他のバージョンでも同じとは限らないので、この結果に依存した検証はしないでください。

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
| SpacemiT IME（`smt.vmadot`） | SIGILL（QEMUはこの拡張に対応していない） |

QEMU 8.2の`-cpu max`では、`CPUID`はAVX2までの対応を報告し、AVX-512のビットは立ちません。この点では、`CPUID`の報告と実際に実行できる命令の範囲は一致しています。

QEMUで性能を測ってはいけません。QEMUは命令の意味を確かめるためのもので、実行時間には意味がありません（付録B.4）。

## A.6 仮想マシンではSMEを使えない

検証環境の仮想マシンでは、SMEを使えません。`__arm_has_sme()`が偽を返し、命令も実行できません（第8章）。機能ビットが立たないだけでなく、機能そのものがゲストに提供されていないようです。SMEの性能は、macOSの上で直接測る必要があります。

## A.7 CPUの上でGPUのコードを検証する

検証環境にはGPUがありませんが、第10章のコードは、CPUで動くソフトウェア実装を使って実行し、結果が正しいことを確認しました。

| API | 使った実装 | 確かめ方 |
| --- | --- | --- |
| Vulkan | lavapipe（Mesaのソフトウェア実装。`mesa-vulkan-drivers`） | `matmul_vk`を実行。検証レイヤ（`VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`）で警告がないことも確認 |
| OpenCL | PoCL（`pocl-opencl-icd`） | `matmul_cl`を実行 |
| WebGPU | Deno（`deno run --unstable-webgpu`）。中身はwgpuで、lavapipeの上で動く | `deno_main.js`を実行。ブラウザ用と同じ`matmul.js`を使う |
| WGSL | naga（`naga-cli`） | 文法と型を検証 |
| Metal | なし | `simdgroup_matrix`版だけ、C++のモックでロジックを確認（A.8節） |

lavapipeは`VK_KHR_cooperative_matrix`に対応していないので、第10.7節のcooperative matrixのシェーダについては、検証環境ではコンパイルと`spirv-val`による検証だけを行いました（実行はRadeon 780Mで行いました）。どの実装もCPUで動くので、性能の数値には意味がありません。

## A.8 実行できない命令のロジックを確かめる

x86のAVX-512、VNNI、BF16、AMX、SpacemiT IME、Metalの`simdgroup_matrix`は、検証環境では実行できませんでした。そこで、カーネルが使う命令の意味を仕様書の疑似コードの通りにCやC++で書いた**代用品**を用意しました。カーネルをこの代用品と組み合わせてネイティブで実行し、ロジックだけを確認しています。

| 対象 | 代用品 | 使い方 |
| --- | --- | --- |
| x86（AVX-512、VNNI、BF16、AMX） | `code/lowprec/emul/immintrin.h` | `-I lowprec/emul`を付けると、`#include <immintrin.h>`でこれが読み込まれる |
| SpacemiT IME | `code/lowprec/rvv_ime.c`の`vmadot_model` | `-DIME_SIMULATE`でインラインアセンブリの代わりに使う |
| Metal `simdgroup_matrix` | `code/gpu/metal/emul/metal_stdlib` | MSLをC++として読み、SIMD-groupごとに1回カーネルを呼ぶ |

本文に載せたカーネルのコードは変更せず、ヘッダの差し替えやマクロだけで切り替えられるようにしました。この方法で確認できるのは、パッキングのレイアウト、添字、補正項の計算といったロジックの部分です。命令そのものの挙動については、筆者による仕様書の疑似コードの解釈が正しいことを前提にしているので、最終的には実機かSDEで確認する必要があります。AVX-512の`f32`のカーネル（第6.3節）も、この方法でロジックを確認しています。

IMEはK3の実機で（第7.5節）、x86はZen 4の実機とSDEで（A.4節）実際に実行し、代用品を使った場合と同じ検証を通ることを確認しました。仕様書で「実装定義」とされていた`C`のタイルのレイアウトも、疑似コードの通りでした。代用品のヘッダは、x86のホストでもそのまま使えます。その場合、AMXのプログラムはOSに許可を求めません（第8.3節）。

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
make check-x86      # AVX2 を QEMU（x86 のホストでは直接）で照合。AVX-512、VNNI、BF16、AMX はビルドだけ
make check-arm      # SVE と SME を QEMU で照合（ベクトル長を変えて 2 通りずつ）
make check-riscv    # RVV を vlen=256 と vlen=512 で照合。IME はビルドだけ
make check-gpu      # WGSL の検証と、lavapipe、PoCL、Deno での照合、Metal のモック
make check          # 上記すべて
```

`check-gpu`は、naga、`glslangValidator`、Vulkanのヘッダ、OpenCLのヘッダ、Denoのうち、インストールされているものだけを使います。見つからないものについては、メッセージを出力して、その検証を飛ばします。

### 性能の測定（実機で走らせる）

```sh
make bench-neon     # aarch64 の実機（M4 Pro など）。第4.7.4節、第6章、第7.4節
make bench-sme      # SME を持つ実機（macOS の M4 など）。第8.5節
make bench-accelerate  # macOS の Accelerate。第6.4.6節（bench-sme からも呼ばれる）
make bench-x86      # x86-64 の実機。CPU の持つ拡張だけを測る。第6.3節、第7.2節、第7.3節
make bench-rvv RVV_CORES="1 9"   # K3。X100 と A100 のコアを 1 つずつ。第6.6節
make bench-ime IME_CORE=9        # K3。A100 のコア。第7.5節
make bench-metal    # macOS。第10.6節
make bench-opencl   # OpenCL が使えるマシン（Radeon など）。第10.4節
make bench-vulkan   # Vulkan が使えるマシン。第10.7節
make serve-webgpu   # ブラウザで WebGPU 版を開くための配信。第10.5節
make bench          # 上記を順に（使えないものは飛ばす）
```

Windowsでは、MSYS2のCLANG64環境で`make bench-opencl`と`make bench-vulkan`を走らせました。必要なパッケージは次の通りです。Vulkan版は単体GPUを優先して選びます。別のデバイスで測るときは、`MATMUL_VK_DEVICE`に番号を与えてください。

```sh
pacman -S make mingw-w64-clang-x86_64-{clang,pkgconf,opencl-icd,opencl-headers,vulkan-loader,vulkan-headers,glslang}
```

計測する行列の大きさは`BENCH_SIZES`（既定は`256 512 1024 2048`）で変えられます。各ターゲットは、そのマシンで使えない命令セットやAPIを飛ばすので、どのマシンでも`make bench`が最後まで実行されるはずです。出力の形式は付録B.4にまとめました。
