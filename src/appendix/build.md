# 付録A: ビルドと実行環境

> [骨子]以下のコマンドは執筆環境で実際に動かして確認したものである。読者が追試する際の出発点として、そのまま載せる。

## A.1 執筆環境

### 自動検証環境

- ホスト：Apple Silicon Mac（M4 Pro, 14コア）
- ゲスト：Ubuntu 24.04（aarch64）を仮想マシンで実行
- ネイティブコンパイラ：gcc 13.3.0 / clang 21
- クロスコンパイラ：`x86_64-linux-gnu-gcc` 13.3.0、`riscv64-linux-gnu-gcc` 13.3.0、`aarch64-linux-gnu-gcc` 13/14
- エミュレータ：QEMU 8.2.2（user-mode emulation）

### 実機

性能の数値はこちらで採る。

| 機械 | 使える命令／API |
| --- | --- |
| Apple M4 Pro (macOS) | NEON (dotprod, bf16, i8mm), SME/SME2, Metal |
| Intel Ice Lake | SSE〜AVX-512, VNNI |
| AMD Zen 4 | SSE〜AVX-512, VNNI, BF16 |
| SpacemiT K3 | RVV 1.0（X100コアVLEN=256 / A100コアVLEN=1024）、SpacemiT IME |
| AMD Radeon | OpenCL, Vulkan |
| Intel SDE | AMXほか、手持ちの実機にないx86拡張 |

## A.2 必要なパッケージ

```sh
sudo apt install build-essential \
    gcc-x86-64-linux-gnu gcc-riscv64-linux-gnu \
    qemu-user qemu-user-static
```

SMEのビルドにはclangが必要（gcc 13はSME未対応）。

## A.3 ビルドと実行のコマンド一覧

| 対象 | ビルド | 実行 |
| --- | --- | --- |
| plain C (native) | `gcc -O3 -march=native` | そのまま |
| NEON | `gcc -O3 -march=armv8.2-a+dotprod+bf16` | そのまま |
| NEON i8mm | `gcc -O3 -march=armv8.6-a+i8mm` | そのまま（下記A.5参照） |
| SVE | `aarch64-linux-gnu-gcc -O3 -march=armv8.2-a+sve -static` | `qemu-aarch64 -cpu max,sve512=on ./a.out` |
| SME | `clang -O2 --target=aarch64-linux-gnu -march=armv9-a+sme -static` | `qemu-aarch64 -cpu max ./a.out` |
| x86 AVX2 | `x86_64-linux-gnu-gcc -O3 -mavx2 -mfma -static` | `qemu-x86_64 -cpu max ./a.out` |
| x86 AVX-512 | `x86_64-linux-gnu-gcc -O3 -mavx512f -mavx512bw -mavx512dq -mavx512vl -static` | 実行不可（QEMU 8.2のTCGはAVX-512未対応。SDEで実行する） |
| x86 VNNI / BF16 / AMX | `x86_64-linux-gnu-gcc -O3 -mavx512vnni -mavx512bf16 -mamx-tile -mamx-bf16 -static` | 実行不可（QEMU 8.2はSIGILL） |
| RVV | `riscv64-linux-gnu-gcc -O3 -march=rv64gcv -static` | `qemu-riscv64 -cpu rv64,v=true,vlen=256 ./a.out` |
| RVV（実機） | K3上で `gcc -O3 -march=rv64gcv` | `taskset -c <core> ./a.out` |
| SpacemiT IME | K3上でビルド（拡張の指定はツールチェーン依存） | A100コアに `taskset` |

- クロスビルドは `-static` を付けるのが簡単（`qemu-*-static` にライブラリパスを教える必要がなくなる）。
- RVVの `vlen` は変えられる。`vlen=256` と `vlen=512` の両方で走らせて、ベクトル長非依存に書けているかを確認するとよい。
- SVEも同様に `sve128=on` / `sve256=on` / `sve512=on` を切り替えられる。

### SpacemiT K3でコアを選ぶ（要確認）

K3はVLENの違う2種類のコアを積んでいる。狙ったコアで測るには、まずカーネルとスケジューラが2種類のコアをどう扱っているかを調べる必要がある。以下は出発点であって、確認済みの手順ではない。

```sh
lscpu                       # コアの構成を確認する
cat /proc/cpuinfo           # コアごとの isa 文字列を見る
taskset -c 0 ./bench        # コア 0 に貼り付けてみる
```

確認したいこと：

- `taskset` で狙ったコアに固定できるか。異種コア構成では、スケジューラが勝手に移すことがある。
- コア番号とX100 / A100の対応。`/proc/cpuinfo` の `isa` 文字列やVLENで判別できるか。
- プログラム側で `__riscv_vsetvlmax_e32m1()` を印字し、**意図したコアで走っていることを毎回確認する**。これが一番確実なので、ベンチマークの出力に必ず入れる。
- SpacemiT IMEはA100コアにしかないはずなので、X100コアで実行したときの挙動（不正命令になるか）も確かめる。

## A.4 Intel SDE

手持ちの実機にないx86拡張（AMXなど）はIntel SDE（Software Development Emulator）で動かせる。QEMUと違い、新しい命令セット拡張への追従が速いのが利点。

```sh
# CPU を指定して実行する
sde64 -spr -- ./a.out          # Sapphire Rapids (AMX-BF16, AMX-INT8, AVX-512 一式)
sde64 -gnr -- ./a.out          # Granite Rapids
sde64 -dmr -- ./a.out          # Diamond Rapids (AVX10.2 など)
```

- AMXを使うプログラムでも、SDE上ではOSのXFD許可要求（`arch_prctl(ARCH_REQ_XCOMP_PERM, ...)`）が必要かどうかがホストOSに依存する。実機とSDEで挙動が違いうる点は本文（第8.3節）に注記する。
- 命令の意味の検証には十分だが、性能の測定には使えない（エミュレーションなので）。AMXの性能について書くときは、実測ではなく仕様上のスループットの議論であることを明記する。

## A.5 QEMUで「動くもの」「動かないもの」

但し書き：QEMUが公式にサポートを表明しているx86のSIMD拡張の範囲と、実際に実行できる命令の範囲は一致しない。以下は執筆時点のQEMU 8.2.2でたまたま動いた／動かなかったという観測にすぎず、将来のバージョンでも同じとは限らない。ここに依存した検証をしないこと（本文第4.8節のコラムも参照）。実測した結果：

| 命令 | 結果 |
| --- | --- |
| x86 SSE / AVX / AVX2 / FMA | 動く |
| x86 AVX-512（F を含むすべて） | SIGILL。`-cpu max,+avx512f` と指定しても「TCG doesn't support requested feature」と警告される |
| x86 AVX-512 VNNI (`VPDPBUSD`) | SIGILL |
| x86 AVX-512 BF16 (`VDPBF16PS`) | SIGILL |
| x86 AMX（`TILEZERO` すら） | SIGILL |
| aarch64 SVE / SVE2 | 動く |
| aarch64 SME / SME2 | 動く |
| aarch64 i8mm (`SMMLA`) | 動く |
| RISC-V V 1.0 | 動く |

### QEMUのCPUIDとAVX-512

QEMU 8.2の `-cpu max` は `CPUID` でAVX2までを申告し、AVX-512関連のビットは立てない。第4章の `vecadd/x86.c` で確認した通り、AVX-512の命令（EVEXエンコーディング）を実行しようとすると最初の1命令で不正命令になる。つまり、CPUIDの申告と実際に動く命令の範囲はこの点では一致している。第4.2節のAVX-512版はビルドが通ることまでを確認しており、実行の検証はIntel SDEで行う（第4.8節のコラムも参照）。

## A.6 仮想マシンが機能ビットを隠すことがある

執筆環境の仮想マシンでは `/proc/cpuinfo` のFeaturesに `i8mm` が現れないが、`SMMLA`（`vmmlaq_s32`）はネイティブで正しく動く。ハイパーバイザが機能ビットを転送していないだけである。`getauxval(AT_HWCAP2)` によるディスパッチはこの環境で偽になるので、実測時は直接指定でビルドする。

## A.7 リポジトリの構成とビルド

```text
code/
  common/    共通のベンチマークハーネスと参照実装
  vecadd/    第4章のベクトル加算
  matmul/    第5〜6章の行列乗算
  lowprec/   第7章の低精度・行列命令
  accel/     第8章の AMX / SME
  gpu/       第10章の OpenCL / WebGPU / Metal / Vulkan
```

### 正当性の検証（どの環境でも走る）

```sh
make check-native   # ネイティブ実行して参照実装と照合
make check-x86      # SSE / AVX2 を QEMU で照合。AVX-512 / VNNI / BF16 / AMX はビルドのみ
make check-arm      # SVE / SME を QEMU で照合
make check-riscv    # RVV を vlen=256 と vlen=512 の 2 通りで照合
make check          # 上記すべて
```

### 性能の測定（実機で走らせる）

実機を持っている読者がそのまま追試できるように、対象ごとにベンチマークのターゲットを用意する。いずれも参照実装との照合を先に行ってから測る。

```sh
make bench-neon     # aarch64 実機（Apple M4 Pro など）
make bench-sme      # SME 対応の aarch64 実機。macOS では -march=armv8-a+sme
make bench-x86      # x86-64 実機。AVX2 / AVX-512 / VNNI / BF16 を CPU に応じて自動選択
make bench-metal    # macOS
make bench-opencl   # OpenCL が使える環境（Radeon など）
make bench-vulkan   # Vulkan が使える環境
make bench          # 実行できるものだけを走らせる
```

- 各ターゲットは「使えない命令セットは黙って飛ばす」ようにし、どの環境でも `make bench` が最後まで通るようにする。
- 出力は `N`, 実装名, GFLOP/s, 参照実装との相対誤差のTSV。そのまま本文の表に貼れる形式にしておく。
- 測定した機械の情報（`uname -m`、CPU名、コンパイラのバージョン）を出力の先頭に付ける。本文に数値を載せるときはこれを添える。
