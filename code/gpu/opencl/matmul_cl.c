/* 10.4 OpenCL のホスト側。第9.6節の 5 ステップを素の C で書いたもの。
 *
 *   ./matmul_cl [n ...]      カーネルは実行時に matmul.cl を読んでコンパイルする
 *
 * ビルド: cc -std=c17 -O2 matmul_cl.c ../../common/matmul_ref.c ../../common/bench.c -lOpenCL -lm */
#include "../../common/bench.h"
#define CL_TARGET_OPENCL_VERSION 120    /* 広く動くように OpenCL 1.2 の API で書く */
#if defined(__APPLE__)
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../../common/matmul_ref.h"

#define CHECK(e) do { cl_int err_ = (e); if (err_ != CL_SUCCESS) { \
    fprintf(stderr, "%s:%d: OpenCL error %d\n", __FILE__, __LINE__, err_); exit(1); } } while (0)

struct kernel_info {
    const char *name;
    size_t block;           /* workgroup 1 つが担当する C のブロックの大きさ */
    int tm;                 /* 0 以外なら -DTM=tm でコンパイルし直したものを使う（10.3節の表10-4） */
    const char *label;      /* 出力に使う名前（NULL なら name） */
    cl_program program;
};

static struct kernel_info kernels[] = {
    { .name = "naive", .block = 16 }, { .name = "tiled", .block = 16 }, { .name = "regtile", .block = 64 },
    { .name = "regtile", .block = 16,  .tm = 1, .label = "regtile_1x1" },
    { .name = "regtile", .block = 32,  .tm = 2, .label = "regtile_2x2" },
    { .name = "regtile", .block = 128, .tm = 8, .label = "regtile_8x8" },
};
#define NKERNELS (sizeof kernels / sizeof kernels[0])
#define LABEL(k) ((k)->label ? (k)->label : (k)->name)

static cl_context context;
static cl_command_queue queue;
static cl_program program;

static char *read_file(const char *path)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) { perror(path); exit(1); }
    fseek(fp, 0, SEEK_END);
    long len = ftell(fp);
    rewind(fp);
    char *s = malloc((size_t)len + 1);
    if (fread(s, 1, (size_t)len, fp) != (size_t)len) { perror(path); exit(1); }
    s[len] = '\0';
    fclose(fp);
    return s;
}

// ANCHOR: setup
static void setup(const char *source_path)
{
    /* 1. プラットフォームとデバイスを選び、コンテキストとキューを作る */
    cl_platform_id platform;
    cl_device_id device;
    CHECK(clGetPlatformIDs(1, &platform, NULL));
    CHECK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_DEFAULT, 1, &device, NULL));
    char name[256];
    CHECK(clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof name, name, NULL));
    printf("# device: %s\n", name);

    cl_int err;
    context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    CHECK(err);
    queue = clCreateCommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, &err);
    CHECK(err);

    /* 3. カーネルのソースを実行時にコンパイルする */
    char *src = read_file(source_path);
    program = clCreateProgramWithSource(context, 1, (const char **)&src, NULL, &err);
    CHECK(err);
    if (clBuildProgram(program, 1, &device, "", NULL, NULL) != CL_SUCCESS) {
        char log[16384];
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
        fprintf(stderr, "%s\n", log);
        exit(1);
    }
    free(src);
}
// ANCHOR_END: setup

/* TM を変えた版は、同じソースを -DTM=... でコンパイルし直した別のプログラムから取る。
 * private メモリ（レジスタから溢れた分）の大きさも報告する */
static void build_variants(const char *source_path)
{
    cl_device_id device;
    CHECK(clGetContextInfo(context, CL_CONTEXT_DEVICES, sizeof device, &device, NULL));
    char *src = read_file(source_path);
    for (size_t k = 0; k < NKERNELS; k++) {
        struct kernel_info *ki = &kernels[k];
        if (ki->tm == 0) {
            ki->program = program;
        } else {
            char options[32];
            snprintf(options, sizeof options, "-DTM=%d", ki->tm);
            cl_int err;
            ki->program = clCreateProgramWithSource(context, 1, (const char **)&src, NULL, &err);
            CHECK(err);
            if (clBuildProgram(ki->program, 1, &device, options, NULL, NULL) != CL_SUCCESS) {
                char log[16384];
                clGetProgramBuildInfo(ki->program, device, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
                fprintf(stderr, "%s: %s\n", LABEL(ki), log);
                exit(1);
            }
        }
        if (strcmp(ki->name, "regtile") == 0) {
            cl_int err;
            cl_kernel kernel = clCreateKernel(ki->program, ki->name, &err);
            CHECK(err);
            cl_ulong priv = 0, local = 0;
            CHECK(clGetKernelWorkGroupInfo(kernel, device, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof priv, &priv, NULL));
            CHECK(clGetKernelWorkGroupInfo(kernel, device, CL_KERNEL_LOCAL_MEM_SIZE, sizeof local, &local, NULL));
            printf("# %s: private memory %llu bytes, local memory %llu bytes\n",
                   LABEL(ki), (unsigned long long)priv, (unsigned long long)local);
            clReleaseKernel(kernel);
        }
    }
    free(src);
}

/* C = A · B を走らせる。reps 回 dispatch して、1 回あたりの秒数を返す */
static double run(const struct kernel_info *ki, size_t l, size_t m, size_t n,
                  float *c, const float *a, const float *b, int reps)
{
    // ANCHOR: run
    cl_int err;
    /* 2. バッファを確保し、ホストのデータを写す */
    cl_mem bufA = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                 l * m * sizeof(float), (void *)a, &err);
    CHECK(err);
    cl_mem bufB = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                 m * n * sizeof(float), (void *)b, &err);
    CHECK(err);
    cl_mem bufC = clCreateBuffer(context, CL_MEM_WRITE_ONLY, l * n * sizeof(float), NULL, &err);
    CHECK(err);

    /* 4. 引数を設定して dispatch する。大域の大きさは block の倍数に切り上げる */
    cl_kernel kernel = clCreateKernel(ki->program, ki->name, &err);
    CHECK(err);
    cl_uint ul = (cl_uint)l, um = (cl_uint)m, un = (cl_uint)n;
    CHECK(clSetKernelArg(kernel, 0, sizeof ul, &ul));
    CHECK(clSetKernelArg(kernel, 1, sizeof um, &um));
    CHECK(clSetKernelArg(kernel, 2, sizeof un, &un));
    CHECK(clSetKernelArg(kernel, 3, sizeof bufC, &bufC));
    CHECK(clSetKernelArg(kernel, 4, sizeof bufA, &bufA));
    CHECK(clSetKernelArg(kernel, 5, sizeof bufB, &bufB));
    size_t groups_x = (n + ki->block - 1) / ki->block, groups_y = (l + ki->block - 1) / ki->block;
    size_t local[2] = { 16, 16 };
    size_t global[2] = { groups_x * 16, groups_y * 16 };
    cl_event first = NULL, last = NULL;
    for (int r = 0; r < reps; r++) {
        cl_event ev;
        CHECK(clEnqueueNDRangeKernel(queue, kernel, 2, NULL, global, local, 0, NULL, &ev));
        if (r == 0) first = ev;
        if (r == reps - 1) last = ev; else if (r != 0) clReleaseEvent(ev);
    }

    /* 5. 完了を待って読み戻す（blocking read） */
    CHECK(clEnqueueReadBuffer(queue, bufC, CL_TRUE, 0, l * n * sizeof(float), c, 0, NULL, NULL));

    /* GPU 側の時計：最初の dispatch の開始から最後の dispatch の終了まで */
    cl_ulong t_start, t_end;
    CHECK(clGetEventProfilingInfo(first, CL_PROFILING_COMMAND_START, sizeof t_start, &t_start, NULL));
    CHECK(clGetEventProfilingInfo(last, CL_PROFILING_COMMAND_END, sizeof t_end, &t_end, NULL));
    // ANCHOR_END: run
    double sec = (double)(t_end - t_start) * 1e-9 / reps;

    /* イベントの時刻の単位がナノ秒でない実装がある（macOS の Apple Silicon では
     * 約 41.7 ns 刻みの値が返り、41.7 倍速く見えた）。ホストの時計でも測り直し、
     * 大きく食い違うならホストの時計を使う。ホストの時計は起動の時間を含むので
     * 少し長めに出るが、桁が違うことはない */
    if (reps > 1) {
        CHECK(clFinish(queue));
        double h0 = now_sec();
        for (int r = 0; r < reps; r++)
            CHECK(clEnqueueNDRangeKernel(queue, kernel, 2, NULL, global, local, 0, NULL, NULL));
        CHECK(clFinish(queue));
        double host = (now_sec() - h0) / reps;
        if (sec < 0.5 * host) {
            static int warned = 0;
            if (!warned) {
                printf("# warning: event profiling (%.3g s) disagrees with host clock (%.3g s); using host clock\n",
                       sec, host);
                warned = 1;
            }
            sec = host;
        }
    }

    if (last != first) clReleaseEvent(last);
    clReleaseEvent(first);
    clReleaseKernel(kernel);
    clReleaseMemObject(bufA);
    clReleaseMemObject(bufB);
    clReleaseMemObject(bufC);
    return sec;
}

static const size_t check_sizes[][3] = {
    { 1, 1, 1 }, { 7, 13, 5 }, { 33, 17, 65 }, { 67, 131, 45 }, { 130, 70, 200 },
};

int main(int argc, char **argv)
{
    const char *dir = getenv("MATMUL_CL_DIR");
    char path[1024];
    snprintf(path, sizeof path, "%s/matmul.cl", dir ? dir : ".");
    setup(path);
    build_variants(path);

    int ok = 1;
    for (size_t ki = 0; ki < NKERNELS; ki++) {
        int kok = 1;
        for (size_t s = 0; s < sizeof check_sizes / sizeof check_sizes[0]; s++) {
            size_t l = check_sizes[s][0], m = check_sizes[s][1], n = check_sizes[s][2];
            float *a = malloc(l * m * 4), *b = malloc(m * n * 4), *c = malloc(l * n * 4), *r = malloc(l * n * 4);
            fill_small_int(l * m, a, 1);
            fill_small_int(m * n, b, 2);
            matmul_ref(l, m, n, (float (*)[n])r, (const float (*)[m])a, (const float (*)[n])b);
            run(&kernels[ki], l, m, n, c, a, b, 1);
            if (!exactly_equal(l * n, c, r)) {
                printf("# FAIL %s: l=%zu m=%zu n=%zu\n", LABEL(&kernels[ki]), l, m, n);
                kok = 0;
            }
            free(a); free(b); free(c); free(r);
        }
        printf("# check %-24s %s\n", LABEL(&kernels[ki]), kok ? "OK" : "FAIL");
        ok &= kok;
    }
    if (!ok) return 1;

    if (argc > 1) printf("n\tkernel\tGFLOP/s\n");
    for (int s = 1; s < argc; s++) {
        size_t n = strtoul(argv[s], NULL, 10);
        float *a = malloc(n * n * 4), *b = malloc(n * n * 4), *c = malloc(n * n * 4);
        fill_random(n * n, a, 3);
        fill_random(n * n, b, 4);
        for (size_t ki = 0; ki < NKERNELS; ki++) {
            run(&kernels[ki], n, n, n, c, a, b, 1);             /* 1 回目は捨てる */
            double sec = run(&kernels[ki], n, n, n, c, a, b, 10);
            printf("%zu\t%s\t%.1f\n", n, LABEL(&kernels[ki]), gemm_gflops(n, sec));
        }
        free(a); free(b); free(c);
    }
    return 0;
}
