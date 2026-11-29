/* 6章冒頭・7.4 AArch64 の理論ピークを求めるために、クロックと FMLA／SDOT／SMMLA／
   BFDOT／BFMMLA のレイテンシとスループットを測る（表6-1、表7-5）。
   ビルド: cc -O2 -march=armv8.6-a+dotprod+i8mm+bf16 matmul/neon_peak.c -o bin/neon_peak */
#include <stdbool.h>
#include <stdio.h>
#include <time.h>

#if defined(__linux)
#include <sys/auxv.h>

static bool has_dotprod(void) {
    unsigned long hwcap = getauxval(AT_HWCAP);
    return hwcap & HWCAP_ASIMDDP;
}

static bool has_i8mm(void) {
    unsigned long hwcap2 = getauxval(AT_HWCAP2);
    return hwcap2 & HWCAP2_I8MM;
}

static bool has_bf16(void) {
    unsigned long hwcap2 = getauxval(AT_HWCAP2);
    return hwcap2 & HWCAP2_BF16;
}

#elif defined(__APPLE__)
#include <sys/sysctl.h>

static bool query_cpu_feature(const char *name) {
    int result = 0;
    size_t len = sizeof(result);
    int ok = sysctlbyname(name, &result, &len, NULL, 0);
    return ok == 0 && result != 0;
}

static bool has_dotprod(void) {
    return query_cpu_feature("hw.optional.arm.FEAT_DotProd");
}

static bool has_i8mm(void) {
    return query_cpu_feature("hw.optional.arm.FEAT_I8MM");
}

static bool has_bf16(void) {
    return query_cpu_feature("hw.optional.arm.FEAT_BF16");
}

#else

static bool has_dotprod(void) {
    return false;
}

static bool has_i8mm(void) {
    return false;
}

static bool has_bf16(void) {
    return false;
}

#endif

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

#define ITER 20000000L
#define S(x) #x
/* op vD.<td>, v0.<ts>, v1.<ts or lane> */
#define OP(op, td, ts, d) op " v" S(d) "." td ", v0." ts ", v1." ts "\n\t"
#define OPL(op, td, ts, lane, d) op " v" S(d) "." td ", v0." ts ", v1." lane "\n\t"
#define IND16(M) M(2) M(3) M(4) M(5) M(6) M(7) M(8) M(9) \
                 M(10) M(11) M(12) M(13) M(14) M(15) M(16) M(17)
#define DEP16(M) M(2) M(2) M(2) M(2) M(2) M(2) M(2) M(2) \
                 M(2) M(2) M(2) M(2) M(2) M(2) M(2) M(2)
#define CLOB "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11", \
             "v12","v13","v14","v15","v16","v17","cc"
#define ZERO "movi v0.16b, #0\n\t" "movi v1.16b, #0\n\t" \
    ".irp r,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17\n\t movi v\\r\\().16b, #0\n\t .endr\n\t"
/* 1 反復で 64 命令 */
#define BENCH(name, body) \
    static double name(void) { long n = ITER; double t = now(); \
        __asm__ volatile(ZERO "1:\n\t" body body body body "subs %0, %0, #1\n\tb.ne 1b" \
                         : "+r"(n) :: CLOB); \
        return now() - t; }

#define FMLA(d)   OP("fmla", "4s", "4s", d)
#define FMLAL(d)  OPL("fmla", "4s", "4s", "s[0]", d)
#define SDOTL(d)  OPL("sdot", "4s", "16b", "4b[0]", d)
#define SMMLA(d)  OP("smmla", "4s", "16b", d)
#define BFDOTL(d) OPL("bfdot", "4s", "8h", "2h[0]", d)
#define BFMMLA(d) OP("bfmmla", "4s", "8h", d)

BENCH(fmla_ind, IND16(FMLA))
BENCH(fmla_dep, DEP16(FMLA))
BENCH(fmla_lane_ind, IND16(FMLAL))
BENCH(fmla_lane_dep, DEP16(FMLAL))
__attribute__((target("+dotprod")))
BENCH(sdot_ind, IND16(SDOTL))
__attribute__((target("+dotprod")))
BENCH(sdot_dep, DEP16(SDOTL))
__attribute__((target("+i8mm")))
BENCH(smmla_ind, IND16(SMMLA))
__attribute__((target("+i8mm")))
BENCH(smmla_dep, DEP16(SMMLA))
__attribute__((target("+bf16")))
BENCH(bfdot_ind, IND16(BFDOTL))
__attribute__((target("+bf16")))
BENCH(bfdot_dep, DEP16(BFDOTL))
__attribute__((target("+bf16")))
BENCH(bfmmla_ind, IND16(BFMMLA))
__attribute__((target("+bf16")))
BENCH(bfmmla_dep, DEP16(BFMMLA))

/* 依存する整数加算の連鎖。1 反復で 64 回、1 回 1 サイクル */
static double add_chain(void) {
    long n = ITER, x = 0, one = 1;
    double t = now();
    __asm__ volatile("1:\n\t.rept 64\n\tadd %1, %1, %2\n\t.endr\n\tsubs %0, %0, #1\n\tb.ne 1b"
                     : "+r"(n), "+r"(x) : "r"(one) : "cc");
    return now() - t;
}

static double best(double (*f)(void)) {
    double m = 1e9;
    for (int i = 0; i < 5; i++) { double t = f(); if (t < m) m = t; }
    return m;
}

int main(void) {
    double ops = 64.0 * ITER;
    double ghz = ops / best(add_chain) / 1e9;
    printf("clock (add chain)       %.2f GHz\n", ghz);
    struct { const char *name; double (*ind)(void), (*dep)(void); int macs; bool available; } t[] = {
        {"fmla   v.4s           ", fmla_ind, fmla_dep, 4, true},
        {"fmla   v.4s, v.s[0]   ", fmla_lane_ind, fmla_lane_dep, 4, true},
        {"sdot   v.4s, v.4b[0]  ", sdot_ind, sdot_dep, 16, has_dotprod()},
        {"smmla  v.4s           ", smmla_ind, smmla_dep, 32, has_i8mm()},
        {"bfdot  v.4s, v.2h[0]  ", bfdot_ind, bfdot_dep, 8, has_bf16()},
        {"bfmmla v.4s           ", bfmmla_ind, bfmmla_dep, 16, has_bf16()},
    };
    printf("op                      latency  /cycle  MAC/cycle  peak(G op/s, 1 MAC = 2)\n");
    for (unsigned i = 0; i < sizeof t / sizeof t[0]; i++) {
        if (t[i].available) {
            double lat = best(t[i].dep) * ghz * 1e9 / ops;
            double thr = ops / (best(t[i].ind) * ghz * 1e9);
            printf("%s %6.2f  %6.2f  %9.1f  %6.1f\n", t[i].name, lat, thr,
                   thr * t[i].macs, thr * t[i].macs * 2 * ghz);
        } else {
            printf("%s unavailable\n", t[i].name);
        }
    }
    printf("clock (add chain)       %.2f GHz\n", ops / best(add_chain) / 1e9);
    return 0;
}
