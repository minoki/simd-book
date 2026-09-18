# 本書のコード例のビルドと検証。
# コマンドの根拠は付録 A（すべて実測で確認したもの）。

CC_NATIVE   ?= gcc
CLANG       ?= clang
CC_X86      ?= x86_64-linux-gnu-gcc
CC_RISCV    ?= riscv64-linux-gnu-gcc
CC_AARCH64  ?= aarch64-linux-gnu-gcc

QEMU_X86     ?= qemu-x86_64 -cpu max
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

# 行列乗算（第6章）。検証・計測のドライバと 5 重ループはどの実装でも共通
MATMUL_COMMON := matmul/bench_matmul.c matmul/framework.c common/matmul_ref.c common/bench.c -lm
MATMUL_OPT    := $(OPT) -Wno-unknown-pragmas
# 出力の先頭にビルドの条件を印字させる
buildflags     = -DBUILD_FLAGS='"$(strip $(1))"'
BENCH_SIZES   ?= 256 512 1024 2048

.PHONY: all check check-native check-x86 check-arm check-riscv \
        bench bench-neon bench-sme bench-x86 bench-rvv bench-ime \
        bench-metal bench-opencl bench-vulkan \
        clean

all: check

$(BIN):
	mkdir -p $(BIN)

# --- ネイティブ実行して性能も測る（本書で数値を載せるのはここだけ） ---
check-native: $(BIN)
	@echo "== native (plain C / NEON) =="
	$(CC_NATIVE) $(OPT) vecadd/plain.c -o $(BIN)/vecadd_plain && $(BIN)/vecadd_plain
	$(CC_NATIVE) $(OPT) vecadd/gnuvec.c -o $(BIN)/vecadd_gnuvec && $(BIN)/vecadd_gnuvec
ifeq ($(shell uname -m),aarch64)
	$(CC_NATIVE) $(OPT) vecadd/neon.c -o $(BIN)/vecadd_neon && $(BIN)/vecadd_neon
	$(CC_NATIVE) $(OPT) vecadd/hsum.c -o $(BIN)/hsum_neon && $(BIN)/hsum_neon
	$(CC_NATIVE) $(OPT) -fopenmp-simd vecadd/sum.c common/bench.c -lm -o $(BIN)/sum_neon && $(BIN)/sum_neon
endif
	$(CC_NATIVE) $(OPT) matmul/layout_demo.c -o $(BIN)/layout_demo && $(BIN)/layout_demo
	$(CC_NATIVE) $(OPT) matmul/check_demo.c common/matmul_ref.c -lm -o $(BIN)/check_demo && $(BIN)/check_demo
	$(CC_NATIVE) $(MATMUL_OPT) $(NOVEC_GCC) matmul/scalar.c $(MATMUL_COMMON) -o $(BIN)/matmul_scalar && $(BIN)/matmul_scalar
	$(CC_NATIVE) $(MATMUL_OPT) matmul/autovec.c $(MATMUL_COMMON) -o $(BIN)/matmul_autovec && $(BIN)/matmul_autovec
ifeq ($(shell uname -m),aarch64)
	$(CLANG) $(MATMUL_OPT) matmul/neon.c $(MATMUL_COMMON) -o $(BIN)/matmul_neon && $(BIN)/matmul_neon
endif
	@echo "TODO: lowprec/neon_dot.c lowprec/neon_mmla.c lowprec/neon_bfmmla.c"

# --- x86: AVX2 / AVX-512 は QEMU で照合。VNNI/BF16/AMX はビルドのみ ---
check-x86: $(BIN)
	@echo "== x86 (qemu) =="
	# vecadd/x86.c は関数ごとの target 属性で命令セットを指定するので -m オプションは不要。
	# AVX-512 の関数は QEMU (TCG) では実行できないので、SSE と AVX だけ QEMU で照合する（付録 A.5）。
	$(CC_X86) $(OPT) -DSKIP_AVX512 -static vecadd/x86.c -o $(BIN)/vecadd_x86 && $(QEMU_X86) $(BIN)/vecadd_x86
	$(CC_X86) $(OPT) -static vecadd/x86.c -o $(BIN)/vecadd_x86_avx512   # AVX-512 込み。SDE で実行する
	$(CC_X86) $(OPT) -static vecadd/gnuvec.c -o $(BIN)/vecadd_gnuvec_x86 && $(QEMU_X86) $(BIN)/vecadd_gnuvec_x86
	$(CC_X86) $(OPT) -static vecadd/hsum.c -o $(BIN)/hsum_x86 && $(QEMU_X86) $(BIN)/hsum_x86
	$(CC_X86) $(MATMUL_OPT) $(AVX2_FLAGS) -static matmul/x86_avx2.c $(MATMUL_COMMON) -o $(BIN)/matmul_avx2 && $(QEMU_X86) $(BIN)/matmul_avx2
	# AVX-512 はビルドだけ。検証は $(SDE) -- $(BIN)/matmul_avx512 で（付録 A.4）
	$(CC_X86) $(MATMUL_OPT) -mavx512f -static matmul/x86_avx512.c $(MATMUL_COMMON) -o $(BIN)/matmul_avx512
	@echo "TODO: build-only with $(NOEXEC_FLAGS) (QEMU 8.2 では SIGILL。検証は sde64 -spr で)"

# --- Arm: SVE は sve512=on、SME は clang でビルドして QEMU 実行 ---
check-arm: $(BIN)
	@echo "== aarch64 SVE / SME (qemu) =="
	$(CC_AARCH64) $(OPT) $(SVE_ARCH) -static vecadd/sve.c -o $(BIN)/vecadd_sve
	$(QEMU_ARM_SVE256) $(BIN)/vecadd_sve
	$(QEMU_ARM_SVE) $(BIN)/vecadd_sve
	$(CC_AARCH64) $(OPT) $(SVE_ARCH) -static vecadd/hsum.c -o $(BIN)/hsum_sve && $(QEMU_ARM_SVE) $(BIN)/hsum_sve
	$(CC_AARCH64) $(MATMUL_OPT) $(SVE_ARCH) -static matmul/sve.c $(MATMUL_COMMON) -o $(BIN)/matmul_sve
	$(QEMU_ARM_SVE256) $(BIN)/matmul_sve
	$(QEMU_ARM_SVE) $(BIN)/matmul_sve
	@echo "TODO: $(CLANG) $(OPT) --target=aarch64-linux-gnu $(SME_ARCH) -static, run under $(QEMU_ARM)"

# --- RISC-V: 同じバイナリを vlen=256 と vlen=512 の両方で走らせる ---
check-riscv: $(BIN)
	@echo "== riscv64 RVV (qemu, vlen=256 and 512) =="
	$(CC_RISCV) $(OPT) -march=rv64gcv -static vecadd/rvv.c -o $(BIN)/vecadd_rvv
	$(QEMU_RISCV) $(BIN)/vecadd_rvv
	$(QEMU_RISCV512) $(BIN)/vecadd_rvv
	$(CC_RISCV) $(OPT) -march=rv64gcv -static vecadd/gnuvec.c -o $(BIN)/vecadd_gnuvec_rvv && $(QEMU_RISCV) $(BIN)/vecadd_gnuvec_rvv
	$(CC_RISCV) $(OPT) -march=rv64gcv -static vecadd/hsum.c -o $(BIN)/hsum_rvv && $(QEMU_RISCV) $(BIN)/hsum_rvv
	$(CC_RISCV) $(MATMUL_OPT) -march=rv64gcv -static matmul/rvv.c $(MATMUL_COMMON) -o $(BIN)/matmul_rvv
	$(QEMU_RISCV) $(BIN)/matmul_rvv
	$(QEMU_RISCV512) $(BIN)/matmul_rvv

check: check-native check-x86 check-arm check-riscv

# --- 性能の測定。実機で走らせる（付録 A.7 / 付録 B.4）。 ---
# エミュレータでは絶対に測らない。使えない命令セットは黙って飛ばす。
# 出力は TSV: 測定環境のヘッダ + (n, 実装名, GFLOP/s, 相対誤差)

# 第6.1〜6.4節。aarch64 の実機で走らせる（macOS なら CC_NATIVE=clang、CLANG=clang で）
bench-neon: $(BIN)
ifeq ($(shell uname -m),$(filter $(shell uname -m),aarch64 arm64))
	# 6.1 スカラー基準
	$(CC_NATIVE) $(MATMUL_OPT) $(NOVEC_GCC) $(call buildflags,$(CC_NATIVE) $(MATMUL_OPT) $(NOVEC_GCC)) \
	    matmul/scalar.c $(MATMUL_COMMON) -o $(BIN)/matmul_scalar
	$(BIN)/matmul_scalar $(BENCH_SIZES)
	# 6.2 plain C。ベクトル化あり／なしを並べる
	$(CC_NATIVE) $(MATMUL_OPT) $(call buildflags,$(CC_NATIVE) $(MATMUL_OPT)) \
	    matmul/autovec.c $(MATMUL_COMMON) -o $(BIN)/matmul_autovec_vec
	$(CC_NATIVE) $(MATMUL_OPT) $(NOVEC_GCC) $(call buildflags,$(CC_NATIVE) $(MATMUL_OPT) $(NOVEC_GCC)) \
	    matmul/autovec.c $(MATMUL_COMMON) -o $(BIN)/matmul_autovec_novec
	$(BIN)/matmul_autovec_vec $(BENCH_SIZES)
	$(BIN)/matmul_autovec_novec $(BENCH_SIZES)
	# 6.4 実験 1：カーネル単体、アキュムレータの本数
	$(CLANG) $(MATMUL_OPT) matmul/neon_ukbench.c matmul/neon.c matmul/framework.c \
	    common/matmul_ref.c common/bench.c -lm -o $(BIN)/neon_ukbench && $(BIN)/neon_ukbench
	# 6.4 実験 2・3：パッキングとプリフェッチ
	$(CLANG) $(MATMUL_OPT) $(call buildflags,$(CLANG) $(MATMUL_OPT)) \
	    matmul/neon.c $(MATMUL_COMMON) -o $(BIN)/matmul_neon
	$(BIN)/matmul_neon 16 32 64 96 128 192 $(BENCH_SIZES)
	# 6.4 実験 4：OpenMP（gcc の libgomp を使う）
	$(CC_NATIVE) $(MATMUL_OPT) -fopenmp $(call buildflags,$(CC_NATIVE) $(MATMUL_OPT) -fopenmp) \
	    matmul/neon.c $(MATMUL_COMMON) -o $(BIN)/matmul_neon_omp
	for t in 1 2 4 6 8 10 12 14; do OMP_NUM_THREADS=$$t MATMUL_MC=64 $(BIN)/matmul_neon_omp -f neon_8x8 2048; done
	# 比較対象の OpenBLAS（入っていれば）
	-pkg-config --exists openblas && $(CC_NATIVE) $(MATMUL_OPT) `pkg-config --cflags openblas` \
	    matmul/openblas.c $(MATMUL_COMMON) `pkg-config --libs openblas` -o $(BIN)/matmul_openblas && \
	    OPENBLAS_NUM_THREADS=1 $(BIN)/matmul_openblas $(BENCH_SIZES)
endif
	@echo "TODO: dotprod / i8mm / bf16 (第7章)"

bench-sme:
	@echo "TODO: SME 対応の実機で測る。macOS では -march=armv8-a+sme"

# 第6.3節。x86-64 の実機（Ice Lake / Zen 4）で走らせる
bench-x86: $(BIN)
ifeq ($(shell uname -m),x86_64)
	$(CC_NATIVE) $(MATMUL_OPT) $(AVX2_FLAGS) $(call buildflags,$(CC_NATIVE) $(MATMUL_OPT) $(AVX2_FLAGS)) \
	    matmul/x86_avx2.c $(MATMUL_COMMON) -o $(BIN)/matmul_avx2 && $(BIN)/matmul_avx2 $(BENCH_SIZES)
	if grep -qw avx512f /proc/cpuinfo; then \
	    $(CC_NATIVE) $(MATMUL_OPT) -mavx512f $(call buildflags,$(CC_NATIVE) $(MATMUL_OPT) -mavx512f) \
	        matmul/x86_avx512.c $(MATMUL_COMMON) -o $(BIN)/matmul_avx512 && $(BIN)/matmul_avx512 $(BENCH_SIZES); \
	fi
endif
	@echo "TODO: VNNI / BF16 (第7章)"

# 第6.6節。SpacemiT K3 の上で走らせる。RVV_CORES に X100 と A100 のコア番号を 1 つずつ与える
# （対応は付録 A.3 の手順で調べる）。出力の VLMAX で、狙ったコアで走ったかを確かめる
RVV_CORES ?= 0
bench-rvv: $(BIN)
ifeq ($(shell uname -m),riscv64)
	$(CC_NATIVE) $(MATMUL_OPT) -march=rv64gcv $(call buildflags,$(CC_NATIVE) $(MATMUL_OPT) -march=rv64gcv) \
	    matmul/rvv.c $(MATMUL_COMMON) -o $(BIN)/matmul_rvv
	for c in $(RVV_CORES); do taskset -c $$c $(BIN)/matmul_rvv $(BENCH_SIZES); done
endif

bench-ime:
	@echo "TODO: SpacemiT IME を A100 コアで測る"

bench-metal:
	@echo "TODO: macOS で Metal 版を測る"

bench-opencl:
	@echo "TODO: OpenCL が使える環境 (Radeon 等) で測る"

bench-vulkan:
	@echo "TODO: Vulkan が使える環境で測る"

bench: bench-neon bench-sme bench-x86 bench-rvv bench-ime bench-metal bench-opencl bench-vulkan

clean:
	rm -rf $(BIN)
