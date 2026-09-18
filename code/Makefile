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
# 自動ベクトル化を無効にしたビルドも並べて測る (第7.2節)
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
	@echo "TODO: matmul/scalar.c matmul/autovec.c matmul/neon.c"
	@echo "TODO: autovec.c は $(NOVEC_GCC) 付き / 無しの両方を測る"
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
	@echo "TODO: build-only with $(NOEXEC_FLAGS) (QEMU 8.2 では SIGILL。検証は sde64 -spr で)"

# --- Arm: SVE は sve512=on、SME は clang でビルドして QEMU 実行 ---
check-arm: $(BIN)
	@echo "== aarch64 SVE / SME (qemu) =="
	$(CC_AARCH64) $(OPT) $(SVE_ARCH) -static vecadd/sve.c -o $(BIN)/vecadd_sve
	$(QEMU_ARM_SVE256) $(BIN)/vecadd_sve
	$(QEMU_ARM_SVE) $(BIN)/vecadd_sve
	$(CC_AARCH64) $(OPT) $(SVE_ARCH) -static vecadd/hsum.c -o $(BIN)/hsum_sve && $(QEMU_ARM_SVE) $(BIN)/hsum_sve
	@echo "TODO: $(CLANG) $(OPT) --target=aarch64-linux-gnu $(SME_ARCH) -static, run under $(QEMU_ARM)"

# --- RISC-V: 同じバイナリを vlen=256 と vlen=512 の両方で走らせる ---
check-riscv: $(BIN)
	@echo "== riscv64 RVV (qemu, vlen=256 and 512) =="
	$(CC_RISCV) $(OPT) -march=rv64gcv -static vecadd/rvv.c -o $(BIN)/vecadd_rvv
	$(QEMU_RISCV) $(BIN)/vecadd_rvv
	$(QEMU_RISCV512) $(BIN)/vecadd_rvv
	$(CC_RISCV) $(OPT) -march=rv64gcv -static vecadd/gnuvec.c -o $(BIN)/vecadd_gnuvec_rvv && $(QEMU_RISCV) $(BIN)/vecadd_gnuvec_rvv
	$(CC_RISCV) $(OPT) -march=rv64gcv -static vecadd/hsum.c -o $(BIN)/hsum_rvv && $(QEMU_RISCV) $(BIN)/hsum_rvv

check: check-native check-x86 check-arm check-riscv

# --- 性能の測定。実機で走らせる（付録 A.7 / 付録 B.4）。 ---
# エミュレータでは絶対に測らない。使えない命令セットは黙って飛ばす。
# 出力は TSV: 測定環境のヘッダ + (n, 実装名, GFLOP/s, 相対誤差)

bench-neon:
	@echo "TODO: aarch64 実機 (Apple M4 Pro 等) で NEON / dotprod / i8mm / bf16 を測る"

bench-sme:
	@echo "TODO: SME 対応の実機で測る。macOS では -march=armv8-a+sme"

bench-x86:
	@echo "TODO: x86-64 実機 (Ice Lake / Zen 4) で AVX2 / AVX-512 / VNNI / BF16 を測る"

bench-rvv:
	@echo "TODO: RVV 実機 (SpacemiT K3) で測る。taskset で X100 (VLEN=256) と A100 (VLEN=1024) の両方"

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
