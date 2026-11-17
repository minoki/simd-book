/* 6.3・7.3 x86 の理論ピークを求めるために、クロックと FMA／VNNI の
   レイテンシとスループットを測る。
   ビルド: cc -O2 -mavx512f -mavx512vnni matmul/x86_peak.c -o bin/x86_peak
   macOS の clang は .rept の中の $1 をマクロの引数として扱うので、即値は使わない */
#include <stdio.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

#define ITER 20000000L
#define S(x) #x
#define OP(op, r, d) op " %%" r "0, %%" r "1, %%" r S(d) "\n\t"
#define IND12(op, r) OP(op,r,2) OP(op,r,3) OP(op,r,4) OP(op,r,5) OP(op,r,6) OP(op,r,7) \
                     OP(op,r,8) OP(op,r,9) OP(op,r,10) OP(op,r,11) OP(op,r,12) OP(op,r,13)
#define DEP12(op, r) OP(op,r,2) OP(op,r,2) OP(op,r,2) OP(op,r,2) OP(op,r,2) OP(op,r,2) \
                     OP(op,r,2) OP(op,r,2) OP(op,r,2) OP(op,r,2) OP(op,r,2) OP(op,r,2)
#define ZERO "vpxord %%zmm0,%%zmm0,%%zmm0\n\t" "vmovdqa64 %%zmm0,%%zmm1\n\t" \
    ".irp r,2,3,4,5,6,7,8,9,10,11,12,13\n\t vmovdqa64 %%zmm0,%%zmm\\r\n\t .endr\n\t"
#define CLOB "xmm0","xmm1","xmm2","xmm3","xmm4","xmm5","xmm6","xmm7", \
             "xmm8","xmm9","xmm10","xmm11","xmm12","xmm13","cc"
/* 1 反復で 48 命令 */
#define BENCH(name, body) \
    static double name(void) { long n = ITER; double t = now(); \
        __asm__ volatile(ZERO "1:\n\t" body body body body "dec %0\n\tjnz 1b" \
                         : "+r"(n) :: CLOB); \
        return now() - t; }

BENCH(fma_ymm_ind, IND12("vfmadd231ps", "ymm"))
BENCH(fma_zmm_ind, IND12("vfmadd231ps", "zmm"))
BENCH(fma_zmm_dep, DEP12("vfmadd231ps", "zmm"))
BENCH(vnni_zmm_ind, IND12("vpdpbusd", "zmm"))
BENCH(vnni_zmm_dep, DEP12("vpdpbusd", "zmm"))

/* 依存する整数加算の連鎖。1 反復で 48 回、1 回 1 サイクル */
static double add_chain(void) {
    long n = ITER, x = 0, one = 1;
    double t = now();
    __asm__ volatile("1:\n\t.rept 48\n\tadd %2, %1\n\t.endr\n\tdec %0\n\tjnz 1b"
                     : "+r"(n), "+r"(x) : "r"(one) : "cc");
    return now() - t;
}

static double best(double (*f)(void)) {
    double m = 1e9;
    for (int i = 0; i < 5; i++) { double t = f(); if (t < m) m = t; }
    return m;
}

int main(void) {
    double ops = 48.0 * ITER;
    double ghz = ops / best(add_chain) / 1e9;
    printf("clock (add chain)     %.2f GHz\n", ghz);
    struct { const char *name; double (*f)(void); int dep; } t[] = {
        {"vfmadd231ps ymm", fma_ymm_ind, 0},
        {"vfmadd231ps zmm", fma_zmm_ind, 0},
        {"vfmadd231ps zmm", fma_zmm_dep, 1},
        {"vpdpbusd    zmm", vnni_zmm_ind, 0},
        {"vpdpbusd    zmm", vnni_zmm_dep, 1},
    };
    for (unsigned i = 0; i < sizeof t / sizeof t[0]; i++) {
        double cyc = best(t[i].f) * ghz * 1e9;
        if (t[i].dep) printf("%s  latency     %.2f cycles\n", t[i].name, cyc / ops);
        else          printf("%s  throughput  %.2f /cycle\n", t[i].name, ops / cyc);
    }
    printf("clock (add chain)     %.2f GHz\n", ops / best(add_chain) / 1e9);
    return 0;
}
