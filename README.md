# SIMDと行列乗算についてのノート

SIMD命令とGPUを使って行列乗算を速くするためのノートです。素朴な三重ループから始めて、SIMD、キャッシュのブロッキング、低精度の命令、行列アクセラレータ、GPUまで、同じ問題を道具を変えて解いていきます。

扱う命令セットとAPIは次の通りです。

- x86：SSE、AVX、AVX2、AVX-512、AVX-512 VNNI／BF16、AMX（ACEは概要のみ）
- Arm：NEON（dotprod、i8mm、bf16）、SVE、SME
- RISC-V：RVV 1.0、SpacemiT IME
- GPU：OpenCL、WebGPU、Metal、Vulkan

本書はAI（大規模言語モデル）を使って執筆しています。詳しくは「はじめに」を参照してください。

## 構成

| 部 | 内容 |
| --- | --- |
| 第I部 | 並列計算の考え方、SIMDの基礎、各アーキテクチャのSIMD拡張、CからSIMD命令を使う |
| 第II部 | CPUによる行列乗算：方針、実装例、行列乗算向け命令セット拡張、行列アクセラレータ |
| 第III部 | GPUによる行列乗算：GPU概要、GPUを使った行列乗算 |
| 第IV部 | プログラミング言語から見たSIMD、アクセラレータの時代のSIMD |
| 付録 | ビルドと実行環境、ベンチマークの取り方、用語対応表、参考文献 |

## ディレクトリ

```
src/        本文（Markdown）。図は src/images/ に手書きのSVGで置いています
code/       本文に取り込んでいるコード
  vecadd/     第4章：ベクトル加算と水平加算
  matmul/     第5・6章：行列乗算の枠組みと各命令セットのマイクロカーネル
  lowprec/    第7章：VNNI、BF16、SDOT／SMMLA、IMEなど低精度の命令
  accel/      第8章：AMXとSME
  gpu/        第10章：OpenCL、WebGPU、Metal、Vulkan
  common/     計測ハーネスと参照実装
theme/      mdBookに追加するCSS
resources/  参考資料（一部はサブモジュール）
```

`code/`以下の各ディレクトリにも、ファイルごとの説明を書いた`README.md`があります。

## 本のビルド

[mdBook](https://rust-lang.github.io/mdBook/)（0.5系）で生成します。

```sh
mdbook build   # book/ に出力
mdbook serve   # ローカルで確認
```

## コードの検証

コードは`code/`で`make`を使ってビルドし、参照実装と照合します。

```sh
cd code
make check          # 以下をすべて
make check-native   # ネイティブで実行できるもの（plain C、NEONなど）
make check-x86      # x86。AVX2まではQEMUで照合、AVX-512以降はビルドのみ
make check-arm      # SVE、SMEをQEMUで照合
make check-riscv    # RVVをQEMUで照合（VLEN=256と512）
make check-gpu      # Vulkan（lavapipe）、OpenCL（PoCL）、WebGPU（Deno）で照合
```

執筆時の検証環境はApple Silicon Mac上の仮想マシン（Ubuntu 24.04、aarch64）で、gcc 13.3、clang 21、各種クロスコンパイラ、QEMU 8.2.2を使いました。必要なパッケージは付録A（`src/appendix/build.md`）にまとめてあります。SMEのコードと、Armの低精度のカーネルにはclangが必要です。

QEMUで実行できないAVX-512以降の命令、SpacemiT IME、MetalのMSLについては、命令の意味をCやC++で書いた代用品を使って、カーネルの論理だけを確かめています。命令そのものは実機かIntel SDEで確かめる必要があります。

## 性能の測定

性能は実機で測ります。エミュレータの上では測りません。

```sh
make bench-neon     # aarch64の実機（macOSでは CC_NATIVE=clang を付ける）
make bench-sme      # SMEを持つ実機（Apple M4のmacOSなど）
make bench-x86      # x86-64の実機
make bench-rvv      # SpacemiT K3。RVV_CORES でX100とA100のコアを指定
make bench-ime      # SpacemiT K3のA100コア
make bench-metal    # macOS
make bench-opencl   # OpenCLが使える環境
make bench-vulkan   # Vulkanが使える環境
make serve-webgpu   # http://localhost:8000/ をブラウザで開いて測る
```

行列のサイズは`BENCH_SIZES`で変えられます。使えない命令セットの測定は飛ばします。測定の方法と注意点は付録Bにあります。

## 誤りの報告

勘違いや誤りを見つけたら、IssueやPull Requestで教えてください。
