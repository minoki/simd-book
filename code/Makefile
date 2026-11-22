# 本書のコード例のビルドと検証。
# コマンドの根拠は付録 A（すべて実測で確認したもの）。

# ネイティブのコンパイラは CC と CXX。CC は make の組み込みの既定値 cc のままでよいが、
# CXX の既定値 g++ は MSYS2 の CLANG64 環境（Windows）にないので、cc に揃えて c++ にする。
# 組み込みの既定値は ?= では置き換わらないので、origin で調べる
ifeq ($(origin CXX),default)
CXX := c++
endif
CLANG       ?= clang
CC_X86      ?= x86_64-linux-gnu-gcc
CC_RISCV    ?= riscv64-linux-gnu-gcc
CC_AARCH64  ?= aarch64-linux-gnu-gcc

# x86-64 のホストでは QEMU を挟まずに直接実行する（付録 A.3）
ifeq ($(shell uname -m),x86_64)
QEMU_X86     ?=
else
QEMU_X86     ?= qemu-x86_64 -cpu max
endif
QEMU_RISCV   ?= qemu-riscv64 -cpu rv64,v=true,vlen=256
QEMU_RISCV512?= qemu-riscv64 -cpu rv64,v=true,vlen=512
QEMU_ARM     ?= qemu-aarch64 -cpu max
QEMU_ARM_SVE256 ?= qemu-aarch64 -cpu max,sve256=on
QEMU_ARM_SVE ?= qemu-aarch64 -cpu max,sve512=on

# 可変長修飾型を使うので C99 以降 (第5.1.3節)
OPT       := -std=c17 -O3 -Wall -Wextra
# 自動ベクトル化を無効にしたビルドも並べて測る (第6.2節)
NOVEC_GCC   := -fno-tree-vectorize
NOVEC_CLANG := -fno-vectorize -fno-slp-vectorize
# CC が clang なら clang の書き方で（clang の -fno-tree-vectorize は SLP ベクトル化を止めない）
CC_IS_CLANG := $(findstring clang,$(shell $(CC) --version 2>/dev/null))
NOVEC_CC    := $(if $(CC_IS_CLANG),$(NOVEC_CLANG),$(NOVEC_GCC))
SDE       ?= sde64 -spr
NEON_ARCH := -march=armv8.2-a+dotprod+bf16
I8MM_ARCH := -march=armv8.6-a+i8mm
SVE_ARCH  := -march=armv8.2-a+sve
SME_ARCH  := -march=armv9-a+sme
AVX2_FLAGS   := -mavx2 -mfma
AVX512_FLAGS := -mavx512f -mavx512bw -mavx512dq -mavx512vl
# 実行できないが、ビルドが通ることは確認する（付録 A.4）
NOEXEC_FLAGS := -mavx512f -mavx512vnni -mavx512bf16 -mamx-tile -mamx-bf16 -mamx-int8

BIN := bin
# Windows（MSYS2）では実行ファイルに拡張子 .exe を付ける
ifeq ($(OS),Windows_NT)
EXE := .exe
endif

# 行列乗算（第6章）。検証・計測のドライバと 5 重ループはどの実装でも共通
MATMUL_COMMON := matmul/bench_matmul.c matmul/framework.c common/matmul_ref.c common/bench.c -lm
MATMUL_OPT    := $(OPT) -Wno-unknown-pragmas
# 出力の先頭にビルドの条件を印字させる
buildflags     = -DBUILD_FLAGS='"$(strip $(1))"'
BENCH_SIZES   ?= 256 512 1024 2048

# 低精度・行列命令（第7章）
LOWPREC_COMMON := lowprec/bench_lowprec.c lowprec/framework_lp.c common/matmul_ref.c common/bench.c -lm
LOWPREC_NEON   := lowprec/neon_impls.c lowprec/neon_dot.c lowprec/neon_mmla.c lowprec/neon_bf16.c \
                  matmul/neon.c matmul/framework.c
LOWPREC_X86    := lowprec/x86_impls.c lowprec/x86_vnni.c lowprec/x86_bf16.c \
                  matmul/x86_avx512.c matmul/framework.c
# dotprod, i8mm, bf16 を含む
LOWPREC_ARCH   := -march=armv8.6-a
X86_LP_FLAGS   := -mavx512f -mavx512vnni -mavx512bf16

# x86-64 の実機が持つ拡張。Linux は /proc/cpuinfo、macOS は sysctl から集める。
# 表記の違い（avx512_vnni と AVX512VNNI）を吸収するため、小文字にして _ を除く
X86_CPU_FEATURES := $(shell { grep -m1 '^flags' /proc/cpuinfo; \
    sysctl -n machdep.cpu.features machdep.cpu.leaf7_features; } 2>/dev/null | tr 'A-Z' 'a-z' | tr -d '_')
x86_has = $(filter $(1),$(X86_CPU_FEATURES))

# 行列アクセラレータ（第8章）
SME_SRC        := accel/sme/matmul_f32.c $(MATMUL_COMMON)
# macOS（Apple clang）での指定。後ろに +sme-f64f64 を足して使うので、行末にコメントを書かない
SME_MAC_ARCH   ?= -march=armv8-a+sme

.PHONY: all check check-native check-x86 check-arm check-riscv check-gpu \
        bench bench-neon bench-sme bench-x86 bench-rvv bench-ime \
        bench-accelerate bench-metal bench-opencl bench-vulkan serve-webgpu \
        clean help

all: check

help:
	@echo "検証（参照実装と照合する）"
	@echo "  check          以下の check-* をすべて実行"
	@echo "  check-native   ネイティブで実行できるもの（plain C、NEON、代用品を使ったロジックの確認）"
	@echo "  check-x86      x86。AVX2まではQEMUで照合、AVX-512以降はビルドのみ"
	@echo "  check-arm      SVEとSMEをQEMUで照合"
	@echo "  check-riscv    RVVをQEMUで照合（VLEN=256と512）"
	@echo "  check-gpu      Vulkan、OpenCL、WebGPUをソフトウェア実装で照合"
	@echo ""
	@echo "性能の測定（実機で走らせる。使えないものは飛ばす）"
	@echo "  bench          以下の bench-* をすべて実行"
	@echo "  bench-neon     aarch64の実機でスカラー、自動ベクトル化、NEON、OpenBLAS、低精度の命令"
	@echo "  bench-sme      SMEを持つ実機（Apple M4のmacOSなど）"
	@echo "  bench-accelerate macOSのAccelerate（bench-smeからも呼ばれる）"
	@echo "  bench-x86      x86-64の実機でAVX2、AVX-512、VNNI、BF16"
	@echo "  bench-rvv      SpacemiT K3でRVV（RVV_CORES でコアを指定）"
	@echo "  bench-ime      SpacemiT K3のA100コアでIME（IME_CORE でコアを指定）"
	@echo "  bench-metal    macOSでMetal"
	@echo "  bench-opencl   OpenCLが使える環境"
	@echo "  bench-vulkan   Vulkanが使える環境"
	@echo "  serve-webgpu   WebGPU版をhttp://localhost:8000/で配信"
	@echo ""
	@echo "その他"
	@echo "  clean          $(BIN)/ を削除"
	@echo "  help           この一覧を表示"
	@echo ""
	@echo "行列のサイズは BENCH_SIZES で変えられる（既定：$(BENCH_SIZES)）"

$(BIN):
	mkdir -p $(BIN)

# --- ネイティブ実行して性能も測る（本書で数値を載せるのはここだけ） ---
check-native: $(BIN)
	@echo "== native (plain C / NEON) =="
	$(CC) $(OPT) vecadd/plain.c -o $(BIN)/vecadd_plain$(EXE) && $(BIN)/vecadd_plain$(EXE)
	$(CC) $(OPT) vecadd/gnuvec.c -o $(BIN)/vecadd_gnuvec$(EXE) && $(BIN)/vecadd_gnuvec$(EXE)
ifeq ($(shell uname -m),aarch64)
	$(CC) $(OPT) vecadd/neon.c -o $(BIN)/vecadd_neon$(EXE) && $(BIN)/vecadd_neon$(EXE)
	$(CC) $(OPT) vecadd/hsum.c -o $(BIN)/hsum_neon$(EXE) && $(BIN)/hsum_neon$(EXE)
	$(CC) $(OPT) -fopenmp-simd vecadd/sum.c common/bench.c -lm -o $(BIN)/sum_neon$(EXE) && $(BIN)/sum_neon$(EXE)
endif
	$(CC) $(OPT) matmul/layout_demo.c -o $(BIN)/layout_demo$(EXE) && $(BIN)/layout_demo$(EXE)
	$(CC) $(OPT) matmul/check_demo.c common/matmul_ref.c -lm -o $(BIN)/check_demo$(EXE) && $(BIN)/check_demo$(EXE)
	$(CC) $(MATMUL_OPT) $(NOVEC_GCC) matmul/scalar.c $(MATMUL_COMMON) -o $(BIN)/matmul_scalar$(EXE) && $(BIN)/matmul_scalar$(EXE)
	$(CC) $(MATMUL_OPT) matmul/autovec.c $(MATMUL_COMMON) -o $(BIN)/matmul_autovec$(EXE) && $(BIN)/matmul_autovec$(EXE)
ifeq ($(shell uname -m),aarch64)
	$(CLANG) $(MATMUL_OPT) matmul/neon.c $(MATMUL_COMMON) -o $(BIN)/matmul_neon$(EXE) && $(BIN)/matmul_neon$(EXE)
endif
ifeq ($(shell uname -m),aarch64)
	# 第7.4節
	$(CLANG) $(MATMUL_OPT) $(LOWPREC_ARCH) $(LOWPREC_NEON) $(LOWPREC_COMMON) -o $(BIN)/lowprec_neon$(EXE) && $(BIN)/lowprec_neon$(EXE)
endif
	# 第7.2・7.3節の x86 カーネルと第7.5節の IME カーネルのロジックを、命令の意味を C で書いたもので確かめる。
	# 命令そのものの検証ではない（x86 は SDE か実機、IME は K3 の実機で）
	$(CC) $(MATMUL_OPT) -I lowprec/emul $(LOWPREC_X86) $(LOWPREC_COMMON) -o $(BIN)/lowprec_x86_emul$(EXE) && $(BIN)/lowprec_x86_emul$(EXE)
	$(CC) $(MATMUL_OPT) -DIME_SIMULATE lowprec/rvv_ime.c $(LOWPREC_COMMON) -o $(BIN)/lowprec_ime_sim$(EXE) && $(BIN)/lowprec_ime_sim$(EXE)
	# 第8.3節の AMX カーネルも同じ方法で
	$(CC) $(MATMUL_OPT) -I lowprec/emul accel/amx/matmul_bf16.c $(LOWPREC_COMMON) -o $(BIN)/amx_emul$(EXE) && $(BIN)/amx_emul$(EXE)

# --- x86: AVX2 / AVX-512 は QEMU で照合。VNNI/BF16/AMX はビルドのみ ---
check-x86: $(BIN)
	@echo "== x86 (qemu) =="
	# vecadd/x86.c は関数ごとの target 属性で命令セットを指定するので -m オプションは不要。
	# AVX-512 の関数は QEMU (TCG) では実行できないので、SSE と AVX だけ QEMU で照合する（付録 A.5）。
	$(CC_X86) $(OPT) -DSKIP_AVX512 -static vecadd/x86.c -o $(BIN)/vecadd_x86$(EXE) && $(QEMU_X86) $(BIN)/vecadd_x86$(EXE)
	$(CC_X86) $(OPT) -static vecadd/x86.c -o $(BIN)/vecadd_x86_avx512$(EXE)   # AVX-512 込み。SDE で実行する
	$(CC_X86) $(OPT) -static vecadd/gnuvec.c -o $(BIN)/vecadd_gnuvec_x86$(EXE) && $(QEMU_X86) $(BIN)/vecadd_gnuvec_x86$(EXE)
	$(CC_X86) $(OPT) -static vecadd/hsum.c -o $(BIN)/hsum_x86$(EXE) && $(QEMU_X86) $(BIN)/hsum_x86$(EXE)
	$(CC_X86) $(MATMUL_OPT) $(AVX2_FLAGS) -static matmul/x86_avx2.c $(MATMUL_COMMON) -o $(BIN)/matmul_avx2$(EXE) && $(QEMU_X86) $(BIN)/matmul_avx2$(EXE)
	# AVX-512 はビルドだけ。検証は $(SDE) -- $(BIN)/matmul_avx512$(EXE) で（付録 A.4）
	$(CC_X86) $(MATMUL_OPT) -mavx512f -static matmul/x86_avx512.c $(MATMUL_COMMON) -o $(BIN)/matmul_avx512$(EXE)
	# VNNI / BF16 はビルドだけ。検証は $(SDE) -- $(BIN)/lowprec_x86$(EXE) で（付録 A.4）
	$(CC_X86) $(MATMUL_OPT) $(X86_LP_FLAGS) -static $(LOWPREC_X86) $(LOWPREC_COMMON) -o $(BIN)/lowprec_x86$(EXE)
	# AMX はビルドだけ。検証は $(SDE) -- $(BIN)/amx_bf16$(EXE) で（付録 A.4）
	$(CC_X86) $(MATMUL_OPT) -mamx-tile -mamx-bf16 -static accel/amx/matmul_bf16.c $(LOWPREC_COMMON) -o $(BIN)/amx_bf16$(EXE)

# --- Arm: SVE は sve512=on、SME は clang でビルドして QEMU 実行 ---
check-arm: $(BIN)
	@echo "== aarch64 SVE / SME (qemu) =="
	$(CC_AARCH64) $(OPT) $(SVE_ARCH) -static vecadd/sve.c -o $(BIN)/vecadd_sve$(EXE)
	$(QEMU_ARM_SVE256) $(BIN)/vecadd_sve$(EXE)
	$(QEMU_ARM_SVE) $(BIN)/vecadd_sve$(EXE)
	$(CC_AARCH64) $(OPT) $(SVE_ARCH) -static vecadd/hsum.c -o $(BIN)/hsum_sve$(EXE) && $(QEMU_ARM_SVE) $(BIN)/hsum_sve$(EXE)
	$(CC_AARCH64) $(MATMUL_OPT) $(SVE_ARCH) -static matmul/sve.c $(MATMUL_COMMON) -o $(BIN)/matmul_sve$(EXE)
	$(QEMU_ARM_SVE256) $(BIN)/matmul_sve$(EXE)
	$(QEMU_ARM_SVE) $(BIN)/matmul_sve$(EXE)
	# 第8.5節。SME は clang でビルドし、ストリーミングモードのベクトル長を変えて 2 通りで照合する
	$(CLANG) $(MATMUL_OPT) --target=aarch64-linux-gnu $(SME_ARCH) -static $(SME_SRC) -o $(BIN)/sme_f32$(EXE)
	$(QEMU_ARM),sme256=on $(BIN)/sme_f32$(EXE)
	$(QEMU_ARM),sme512=on $(BIN)/sme_f32$(EXE)
	$(CLANG) -std=c17 -O2 --target=aarch64-linux-gnu $(SME_ARCH)+sme-f64f64 -DWITH_SME_F64 -static \
	    accel/sme/sme_ukbench.c -lpthread -o $(BIN)/sme_ukbench$(EXE) && $(QEMU_ARM) $(BIN)/sme_ukbench$(EXE) 1 1000

# --- RISC-V: 同じバイナリを vlen=256 と vlen=512 の両方で走らせる ---
check-riscv: $(BIN)
	@echo "== riscv64 RVV (qemu, vlen=256 and 512) =="
	$(CC_RISCV) $(OPT) -march=rv64gcv -static vecadd/rvv.c -o $(BIN)/vecadd_rvv$(EXE)
	$(QEMU_RISCV) $(BIN)/vecadd_rvv$(EXE)
	$(QEMU_RISCV512) $(BIN)/vecadd_rvv$(EXE)
	$(CC_RISCV) $(OPT) -march=rv64gcv -static vecadd/gnuvec.c -o $(BIN)/vecadd_gnuvec_rvv$(EXE) && $(QEMU_RISCV) $(BIN)/vecadd_gnuvec_rvv$(EXE)
	$(CC_RISCV) $(OPT) -march=rv64gcv -static vecadd/hsum.c -o $(BIN)/hsum_rvv$(EXE) && $(QEMU_RISCV) $(BIN)/hsum_rvv$(EXE)
	$(CC_RISCV) $(MATMUL_OPT) -march=rv64gcv -static matmul/rvv.c $(MATMUL_COMMON) -o $(BIN)/matmul_rvv$(EXE)
	$(QEMU_RISCV) $(BIN)/matmul_rvv$(EXE)
	$(QEMU_RISCV512) $(BIN)/matmul_rvv$(EXE)
	# SpacemiT IME はビルドだけ（QEMU は smt.vmadot を知らない）。検証は K3 の A100 コアで
	$(CC_RISCV) $(MATMUL_OPT) -march=rv64gcv -static lowprec/rvv_ime.c $(LOWPREC_COMMON) -o $(BIN)/lowprec_ime$(EXE)

# --- GPU（第9章・第10章）。道具や実行環境があるものだけ検証する ---
# 執筆環境では、Vulkan は lavapipe（Mesa のソフトウェア実装）、OpenCL は PoCL（CPU 実装）、
# WebGPU は Deno（deno run --unstable-webgpu）の上で走らせて、正当性だけを確かめた
NAGA     ?= naga
GLSLANG  ?= glslangValidator
DENO     ?= deno
VK_SHADERS := naive tiled regtile
# 表10-4 のための、TM × TN を変えたレジスタタイリング版（4 × 4 は regtile そのもの）
VK_REGTILE_TM := 1 2 8
GPU_COMMON := common/matmul_ref.c common/bench.c -lm

# ヘッダの有無はコンパイラに聞く（/usr/include、/opt/homebrew/include、MSYS2 の /clang64/include など）
has_header = $(shell printf '\043include <$(1)>\n' | $(CC) -E -x c - >/dev/null 2>&1 && echo yes)
HAVE_CL_H     := $(call has_header,CL/cl.h)
HAVE_VULKAN_H := $(call has_header,vulkan/vulkan.h)
# リンクするライブラリは pkg-config に聞き、なければ既定の名前で。
# Windows の Vulkan ローダーは vulkan-1 という名前
ifneq ($(MSYSTEM),)
VULKAN_LIBNAME := -lvulkan-1
else
VULKAN_LIBNAME := -lvulkan
endif
OPENCL_LIBS ?= $(or $(shell pkg-config --libs OpenCL 2>/dev/null),-lOpenCL)
VULKAN_LIBS ?= $(or $(shell pkg-config --libs vulkan 2>/dev/null),$(VULKAN_LIBNAME))

check-gpu: $(BIN)
	@echo "== gpu =="
	@if command -v $(NAGA) >/dev/null 2>&1; then \
	    for f in gpu/webgpu/*.wgsl; do $(NAGA) $$f || exit 1; done; \
	else echo "naga が見つからないので WGSL の検証は飛ばす（cargo install naga-cli）"; fi
	@if command -v $(GLSLANG) >/dev/null 2>&1; then \
	    for f in $(VK_SHADERS); do $(GLSLANG) -V --target-env vulkan1.1 -o $(BIN)/$$f.spv gpu/vulkan/$$f.comp >/dev/null || exit 1; done; \
	    for t in $(VK_REGTILE_TM); do $(GLSLANG) -V --target-env vulkan1.1 -DTM=$$t -o $(BIN)/regtile_$${t}x$$t.spv gpu/vulkan/regtile.comp >/dev/null || exit 1; done; \
	    $(GLSLANG) -V --target-env vulkan1.3 -o $(BIN)/coopmat.spv gpu/vulkan/coopmat.comp >/dev/null || exit 1; \
	    if [ -n '$(HAVE_VULKAN_H)' ]; then \
	        $(CC) $(OPT) gpu/vulkan/matmul_vk.c $(GPU_COMMON) $(VULKAN_LIBS) -o $(BIN)/matmul_vk$(EXE) && \
	        MATMUL_VK_DIR=$(BIN) $(BIN)/matmul_vk$(EXE) && \
	        $(CC) $(OPT) gpu/vulkan/matmul_vk_coopmat.c $(GPU_COMMON) $(VULKAN_LIBS) -o $(BIN)/matmul_vk_coopmat$(EXE); \
	    fi; \
	else echo "glslangValidator が見つからないので Vulkan は飛ばす"; fi
	@if [ -n '$(HAVE_CL_H)' ]; then \
	    $(CC) $(OPT) gpu/opencl/matmul_cl.c $(GPU_COMMON) $(OPENCL_LIBS) -o $(BIN)/matmul_cl$(EXE) && \
	    MATMUL_CL_DIR=gpu/opencl $(BIN)/matmul_cl$(EXE); \
	else echo "OpenCL のヘッダが見つからないので飛ばす"; fi
	@if command -v $(DENO) >/dev/null 2>&1; then \
	    $(DENO) run --unstable-webgpu --allow-read gpu/webgpu/deno_main.js; \
	else echo "deno が見つからないので WebGPU は飛ばす"; fi
	# Metal の simd カーネルのロジックを、simdgroup_matrix の代用品の上で確かめる
	$(CXX) -std=c++17 -w -I gpu/metal/emul gpu/metal/emul/simd_check.cpp \
	    -o $(BIN)/metal_simd_check$(EXE) && $(BIN)/metal_simd_check$(EXE)

check: check-native check-x86 check-arm check-riscv check-gpu

# --- 性能の測定。実機で走らせる（付録 A.9 / 付録 B.4）。 ---
# エミュレータでは絶対に測らない。使えない命令セットは黙って飛ばす。
# 出力は TSV: 測定環境のヘッダ + (n, 実装名, GFLOP/s, 相対誤差)

# 第4.7.4節、第6.1〜6.4節、第7.4節。aarch64 の実機で走らせる。
# コンパイラを比べている箇所があるので、CC=clang と CC=gcc（macOS なら MacPorts の gcc-mp-15 など）の
# 2 回走らせる。NEON のカーネルは CC によらず CLANG でもビルドする（第6.4節）
bench-neon: $(BIN)
ifeq ($(shell uname -m),$(filter $(shell uname -m),aarch64 arm64))
	# 表6-1・表7-5：クロックと命令のレイテンシ・スループット
	$(CC) -O2 -march=armv8.6-a+dotprod+i8mm+bf16 matmul/neon_peak.c -o $(BIN)/neon_peak$(EXE) && $(BIN)/neon_peak$(EXE)
	# 4.7.4 総和：L1 に収まる大きさと収まらない大きさ
	$(CC) $(OPT) -fopenmp-simd vecadd/sum.c common/bench.c -lm -o $(BIN)/sum_neon$(EXE)
	$(BIN)/sum_neon$(EXE) 4096
	$(BIN)/sum_neon$(EXE) 1048576
	# 6.1 スカラー基準
	$(CC) $(MATMUL_OPT) $(NOVEC_CC) $(call buildflags,$(CC) $(MATMUL_OPT) $(NOVEC_CC)) \
	    matmul/scalar.c $(MATMUL_COMMON) -o $(BIN)/matmul_scalar$(EXE)
	$(BIN)/matmul_scalar$(EXE) $(BENCH_SIZES)
	# 6.2 plain C。ベクトル化あり／なしを並べる
	$(CC) $(MATMUL_OPT) $(call buildflags,$(CC) $(MATMUL_OPT)) \
	    matmul/autovec.c $(MATMUL_COMMON) -o $(BIN)/matmul_autovec_vec$(EXE)
	$(CC) $(MATMUL_OPT) $(NOVEC_CC) $(call buildflags,$(CC) $(MATMUL_OPT) $(NOVEC_CC)) \
	    matmul/autovec.c $(MATMUL_COMMON) -o $(BIN)/matmul_autovec_novec$(EXE)
	$(BIN)/matmul_autovec_vec$(EXE) $(BENCH_SIZES)
	$(BIN)/matmul_autovec_novec$(EXE) $(BENCH_SIZES)
	# 6.4 実験 1：カーネル単体、アキュムレータの本数
	$(CLANG) $(MATMUL_OPT) matmul/neon_ukbench.c matmul/neon.c matmul/framework.c \
	    common/matmul_ref.c common/bench.c -lm -o $(BIN)/neon_ukbench$(EXE) && $(BIN)/neon_ukbench$(EXE)
ifneq ($(CC_IS_CLANG),clang)
	# 6.4 実験 1 を CC（gcc）でも
	$(CC) $(MATMUL_OPT) matmul/neon_ukbench.c matmul/neon.c matmul/framework.c \
	    common/matmul_ref.c common/bench.c -lm -o $(BIN)/neon_ukbench_cc$(EXE) && $(BIN)/neon_ukbench_cc$(EXE)
endif
	# 6.4 実験 2・3：パッキングとプリフェッチ
	$(CLANG) $(MATMUL_OPT) $(call buildflags,$(CLANG) $(MATMUL_OPT)) \
	    matmul/neon.c $(MATMUL_COMMON) -o $(BIN)/matmul_neon$(EXE)
	$(BIN)/matmul_neon$(EXE) 16 32 64 96 128 192 $(BENCH_SIZES)
	# 6.4.2 ブロックサイズの影響（n = 2048、8 × 8）と、キャッシュブロッキングなし
	for kc in 64 128 256 512 1024; do for mc in 32 64 128 256 512; do \
	    echo "# mc=$$mc kc=$$kc"; MATMUL_MC=$$mc MATMUL_KC=$$kc $(BIN)/matmul_neon$(EXE) -f neon_8x8 2048 | awk '$$2 == "neon_8x8"'; done; done
	MATMUL_MC=4096 MATMUL_KC=4096 MATMUL_NC=4096 $(BIN)/matmul_neon$(EXE) -f neon_8x8 2048 4096
	# 6.4 実験 4：OpenMP（gcc の libgomp を使う）
	$(CC) $(MATMUL_OPT) -fopenmp $(call buildflags,$(CC) $(MATMUL_OPT) -fopenmp) \
	    matmul/neon.c $(MATMUL_COMMON) -o $(BIN)/matmul_neon_omp$(EXE)
	for t in 1 2 4 6 8 10 12 14; do OMP_NUM_THREADS=$$t MATMUL_MC=64 $(BIN)/matmul_neon_omp$(EXE) -f neon_8x8 2048; done
	# 比較対象の OpenBLAS（入っていれば）
	-pkg-config --exists openblas && $(CC) $(MATMUL_OPT) `pkg-config --cflags openblas` \
	    matmul/openblas.c $(MATMUL_COMMON) `pkg-config --libs openblas` -o $(BIN)/matmul_openblas$(EXE) && \
	    OPENBLAS_NUM_THREADS=1 $(BIN)/matmul_openblas$(EXE) $(BENCH_SIZES)
endif
ifeq ($(shell uname -m),$(filter $(shell uname -m),aarch64 arm64))
	# 第7.4節：SDOT / SMMLA / BFDOT / BFMMLA を第6章の f32 版と並べる
	$(CLANG) $(MATMUL_OPT) $(LOWPREC_ARCH) $(call buildflags,$(CLANG) $(MATMUL_OPT) $(LOWPREC_ARCH)) \
	    $(LOWPREC_NEON) $(LOWPREC_COMMON) -o $(BIN)/lowprec_neon$(EXE)
	$(BIN)/lowprec_neon$(EXE) $(BENCH_SIZES)
endif

# 第8.5節。SME を持つ実機（Apple M4 の macOS など）で走らせる
bench-sme: $(BIN)
ifeq ($(shell uname -m),$(filter $(shell uname -m),aarch64 arm64))
	$(CLANG) $(MATMUL_OPT) $(SME_MAC_ARCH) $(call buildflags,$(CLANG) $(MATMUL_OPT) $(SME_MAC_ARCH)) \
	    $(SME_SRC) -o $(BIN)/sme_f32$(EXE)
	$(BIN)/sme_f32$(EXE) $(BENCH_SIZES)
	# 比較用に第6.4節の NEON 版も同じマシンで
	$(CLANG) $(MATMUL_OPT) matmul/neon.c $(MATMUL_COMMON) -o $(BIN)/matmul_neon$(EXE) && $(BIN)/matmul_neon$(EXE) -f neon_8x12 $(BENCH_SIZES)
	# 外積命令のデータ型ごとのスループットと、スレッド数に対するスケーリング
	$(CLANG) -std=c17 -O2 $(SME_MAC_ARCH)+sme-f64f64 -DWITH_SME_F64 accel/sme/sme_ukbench.c -lpthread -o $(BIN)/sme_ukbench$(EXE)
	for t in 1 2 4 6 8 10 12 14; do $(BIN)/sme_ukbench$(EXE) $$t; done
ifeq ($(shell uname -s),Darwin)
	$(MAKE) bench-accelerate
endif
else
	@echo "bench-sme: aarch64 ではないので飛ばす"
endif

# 第6.4.6節・第8.5節。macOS の Accelerate（cblas_sgemm）を、1 スレッドと既定のスレッド数で測る
bench-accelerate: $(BIN)
ifeq ($(shell uname -s),Darwin)
	$(CLANG) $(MATMUL_OPT) $(call buildflags,$(CLANG) $(MATMUL_OPT) -framework Accelerate) \
	    matmul/accelerate.c $(MATMUL_COMMON) -framework Accelerate -o $(BIN)/matmul_accelerate$(EXE)
	VECLIB_MAXIMUM_THREADS=1 $(BIN)/matmul_accelerate$(EXE) $(BENCH_SIZES) 4096
	$(BIN)/matmul_accelerate$(EXE) $(BENCH_SIZES) 4096
else
	@echo "bench-accelerate: macOS ではないので飛ばす"
endif

# 第6.3節。x86-64 の実機（Ice Lake / Zen 4）で走らせる
bench-x86: $(BIN)
ifeq ($(shell uname -m),x86_64)
	$(CC) $(MATMUL_OPT) $(AVX2_FLAGS) $(call buildflags,$(CC) $(MATMUL_OPT) $(AVX2_FLAGS)) \
	    matmul/x86_avx2.c $(MATMUL_COMMON) -o $(BIN)/matmul_avx2$(EXE) && $(BIN)/matmul_avx2$(EXE) $(BENCH_SIZES)
	if [ -n '$(call x86_has,avx512f)' ]; then \
	    $(CC) $(MATMUL_OPT) -mavx512f $(call buildflags,$(CC) $(MATMUL_OPT) -mavx512f) \
	        matmul/x86_avx512.c $(MATMUL_COMMON) -o $(BIN)/matmul_avx512$(EXE) && $(BIN)/matmul_avx512$(EXE) $(BENCH_SIZES); \
	fi
endif
ifeq ($(shell uname -m),x86_64)
	# 第7.2・7.3節。CPU が持っている拡張の実装だけを測る
	if [ -n '$(call x86_has,avx512f)' ]; then \
	    $(CC) $(MATMUL_OPT) $(X86_LP_FLAGS) $(LOWPREC_X86) $(LOWPREC_COMMON) -o $(BIN)/lowprec_x86$(EXE) && \
	    $(BIN)/lowprec_x86$(EXE) -f f32 $(BENCH_SIZES); \
	    if [ -n '$(call x86_has,avx512vnni)' ]; then $(BIN)/lowprec_x86$(EXE) -f vnni $(BENCH_SIZES); fi; \
	    if [ -n '$(call x86_has,avx512bf16)' ]; then $(BIN)/lowprec_x86$(EXE) -f bf16 $(BENCH_SIZES); fi; \
	fi
endif

# K3 で指定したコアに固定して走らせる。A100（cpu 8〜15）は taskset だけでは選べないので、
# 先に /proc/set_ai_thread に PID を書いて移る（付録 A.3）
K3_RUN = sh -c 'if [ "$$1" -ge 8 ]; then echo $$$$ > /proc/set_ai_thread; fi; c=$$1; shift; exec taskset -c $$c "$$@"' k3run

# 第6.6節。SpacemiT K3 の上で走らせる。RVV_CORES に X100（0〜7）と A100（8〜15）のコア番号を
# 1 つずつ与える。出力の VLMAX で、狙ったコアで走ったかを確かめる
RVV_CORES ?= 1 9
bench-rvv: $(BIN)
ifeq ($(shell uname -m),riscv64)
	$(CC) $(MATMUL_OPT) -march=rv64gcv $(call buildflags,$(CC) $(MATMUL_OPT) -march=rv64gcv) \
	    matmul/rvv.c $(MATMUL_COMMON) -o $(BIN)/matmul_rvv$(EXE)
	for c in $(RVV_CORES); do $(K3_RUN) $$c $(BIN)/matmul_rvv$(EXE) $(BENCH_SIZES); done
endif

# 第7.5節。K3 の A100 コアで走らせる。IME_CORE に A100 のコア番号（8〜15）を与える
IME_CORE ?= 9
bench-ime: $(BIN)
ifeq ($(shell uname -m),riscv64)
	$(CC) $(MATMUL_OPT) -march=rv64gcv $(call buildflags,$(CC) $(MATMUL_OPT) -march=rv64gcv) \
	    lowprec/rvv_ime.c $(LOWPREC_COMMON) -o $(BIN)/lowprec_ime$(EXE)
	$(K3_RUN) $(IME_CORE) $(BIN)/lowprec_ime$(EXE) $(BENCH_SIZES)
endif

# 第10.6節。macOS で走らせる
bench-metal: $(BIN)
ifeq ($(shell uname -s),Darwin)
	clang -std=c17 -O2 -fobjc-arc gpu/metal/main.m common/matmul_ref.c \
	    -framework Metal -framework Foundation -o $(BIN)/matmul_metal$(EXE)
	MATMUL_METAL_DIR=gpu/metal $(BIN)/matmul_metal$(EXE) $(BENCH_SIZES) 4096
	@echo "WebGPU（ブラウザ）は make serve-webgpu で配信し、http://localhost:8000/ を開いて測る"
else
	@echo "bench-metal: macOS ではないので飛ばす"
endif

# 第10.4節。OpenCL が使える実機（Radeon など）で走らせる。
# Windows では MSYS2 の CLANG64 環境で、opencl-icd と opencl-headers を入れて走らせる
bench-opencl: $(BIN)
ifeq ($(shell uname -s),Darwin)
	$(CC) $(OPT) gpu/opencl/matmul_cl.c $(GPU_COMMON) -framework OpenCL -o $(BIN)/matmul_cl$(EXE)
	MATMUL_CL_DIR=gpu/opencl $(BIN)/matmul_cl$(EXE) $(BENCH_SIZES) 4096
else ifneq ($(HAVE_CL_H),)
	$(CC) $(OPT) gpu/opencl/matmul_cl.c $(GPU_COMMON) $(OPENCL_LIBS) -o $(BIN)/matmul_cl$(EXE)
	MATMUL_CL_DIR=gpu/opencl $(BIN)/matmul_cl$(EXE) $(BENCH_SIZES) 4096
else
	@echo "bench-opencl: OpenCL のヘッダが見つからないので飛ばす"
endif

# 第10.7節。Vulkan が使える実機で走らせる。coopmat 版は VK_KHR_cooperative_matrix を持つ GPU でだけ測る。
# 単体 GPU を優先して選ぶ。別のデバイスで測るときは MATMUL_VK_DEVICE=番号 を与える
bench-vulkan: $(BIN)
ifeq ($(shell command -v $(GLSLANG)),)
	@echo "bench-vulkan: glslangValidator が見つからないので飛ばす"
else ifeq ($(HAVE_VULKAN_H),)
	@echo "bench-vulkan: Vulkan のヘッダが見つからないので飛ばす"
else
	for f in $(VK_SHADERS); do $(GLSLANG) -V --target-env vulkan1.1 -o $(BIN)/$$f.spv gpu/vulkan/$$f.comp; done
	for t in $(VK_REGTILE_TM); do $(GLSLANG) -V --target-env vulkan1.1 -DTM=$$t -o $(BIN)/regtile_$${t}x$$t.spv gpu/vulkan/regtile.comp; done
	$(CC) $(OPT) gpu/vulkan/matmul_vk.c $(GPU_COMMON) $(VULKAN_LIBS) -o $(BIN)/matmul_vk$(EXE)
	MATMUL_VK_DIR=$(BIN) $(BIN)/matmul_vk$(EXE) $(BENCH_SIZES) 4096
	$(GLSLANG) -V --target-env vulkan1.3 -o $(BIN)/coopmat.spv gpu/vulkan/coopmat.comp
	$(CC) $(OPT) gpu/vulkan/matmul_vk_coopmat.c $(GPU_COMMON) $(VULKAN_LIBS) -o $(BIN)/matmul_vk_coopmat$(EXE)
	# 拡張がなければ終了コード 2 で終わるので、失敗しても先へ進む
	-MATMUL_VK_DIR=$(BIN) $(BIN)/matmul_vk_coopmat$(EXE) $(BENCH_SIZES) 4096
endif

# 第10.5節。ブラウザで WebGPU 版を走らせるための配信
serve-webgpu:
	cd gpu/webgpu && python3 -m http.server 8000

bench: bench-neon bench-sme bench-x86 bench-rvv bench-ime bench-metal bench-opencl bench-vulkan

clean:
	rm -rf $(BIN)
