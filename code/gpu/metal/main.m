/* 10.6 Metal のホスト側（Objective-C）。macOS でビルドして走らせる。
 *
 *   clang -std=c17 -O2 -fobjc-arc main.m ../../common/matmul_ref.c \
 *         -framework Metal -framework Foundation -o matmul_metal
 *   ./matmul_metal [n ...]       カーネルは実行時に matmul.metal を読んでコンパイルする
 *
 * 執筆環境（Linux）ではビルドも実行もできていない。macOS で要確認 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../../common/matmul_ref.h"

/* bench.h は _POSIX_C_SOURCE を定義して Foundation と相性が悪いので、ここでは使わない */
static double gemm_gflops(size_t n, double sec)
{
    return 2.0 * (double)n * (double)n * (double)n / sec * 1e-9;
}

struct kernel_info {
    const char *name;
    NSUInteger block;           /* threadgroup 1 つが担当する C のブロックの大きさ */
    NSUInteger threads_x, threads_y;
    NSUInteger multiple;        /* l と n がこの倍数でないと使えない（simdmat 版） */
    int tm;                     /* 0 以外なら TM=tm を与えてコンパイルし直したものを使う（10.3節の表10-4） */
    const char *label;          /* 出力に使う名前（NULL なら name） */
};

static const struct kernel_info kernels[] = {
    { "naive",   16, 16, 16, 1, 0, NULL },
    { "tiled",   16, 16, 16, 1, 0, NULL },
    { "regtile", 64, 16, 16, 1, 0, NULL },
    { "simdmat", 32, 128, 1, 32, 0, NULL },
    { "regtile", 16, 16, 16, 1, 1, "regtile_1x1" },
    { "regtile", 32, 16, 16, 1, 2, "regtile_2x2" },
    { "regtile", 128, 16, 16, 1, 8, "regtile_8x8" },
};
#define NKERNELS (sizeof kernels / sizeof kernels[0])
#define LABEL(k) ((k)->label ? (k)->label : (k)->name)

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pipelines[NKERNELS];

// ANCHOR: setup
static void setup(NSString *path)
{
    /* 1. デバイスとキュー */
    device = MTLCreateSystemDefaultDevice();
    queue = [device newCommandQueue];
    printf("# device: %s\n", device.name.UTF8String);

    /* 3. MSL のソースを実行時にコンパイルし、カーネルごとにパイプラインを作る */
    NSError *err = nil;
    NSString *src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&err];
    if (!src) { fprintf(stderr, "%s\n", err.description.UTF8String); exit(1); }
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
    if (!lib) { fprintf(stderr, "%s\n", err.description.UTF8String); exit(1); }
    for (size_t k = 0; k < NKERNELS; k++) {
        id<MTLLibrary> l = lib;
        if (kernels[k].tm) {
            /* TM を変えた版は、マクロを与えて同じソースをコンパイルし直す */
            MTLCompileOptions *opt = [MTLCompileOptions new];
            opt.preprocessorMacros = @{ @"TM" : @(kernels[k].tm) };
            l = [device newLibraryWithSource:src options:opt error:&err];
            if (!l) { fprintf(stderr, "%s\n", err.description.UTF8String); exit(1); }
        }
        id<MTLFunction> fn = [l newFunctionWithName:@(kernels[k].name)];
        pipelines[k] = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pipelines[k]) { fprintf(stderr, "%s\n", err.description.UTF8String); exit(1); }
        /* レジスタが足りないと、threadgroup に置けるスレッドの数の上限が下がる */
        if (strcmp(kernels[k].name, "regtile") == 0)
            printf("# %s: maxTotalThreadsPerThreadgroup %lu, threadExecutionWidth %lu, static threadgroup memory %lu bytes\n",
                   LABEL(&kernels[k]), (unsigned long)pipelines[k].maxTotalThreadsPerThreadgroup,
                   (unsigned long)pipelines[k].threadExecutionWidth,
                   (unsigned long)pipelines[k].staticThreadgroupMemoryLength);
    }
}
// ANCHOR_END: setup

/* C = A · B を走らせる。reps 回 dispatch して、1 回あたりの秒数を返す */
static double run(size_t k, uint32_t l, uint32_t m, uint32_t n,
                  float *c, const float *a, const float *b, int reps)
{
    const struct kernel_info *ki = &kernels[k];
    // ANCHOR: run
    /* 2. バッファ。ユニファイドメモリなので、共有（Shared）のバッファを CPU と GPU の両方から使う */
    id<MTLBuffer> bufA = [device newBufferWithBytes:a length:(NSUInteger)l * m * 4
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufB = [device newBufferWithBytes:b length:(NSUInteger)m * n * 4
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufC = [device newBufferWithLength:(NSUInteger)l * n * 4
                                             options:MTLResourceStorageModeShared];
    uint32_t dims[3] = { l, m, n };

    /* 4. コマンドバッファにエンコードして dispatch する */
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pipelines[k]];
    [enc setBuffer:bufA offset:0 atIndex:0];
    [enc setBuffer:bufB offset:0 atIndex:1];
    [enc setBuffer:bufC offset:0 atIndex:2];
    [enc setBytes:dims length:sizeof dims atIndex:3];
    MTLSize groups = MTLSizeMake((n + ki->block - 1) / ki->block, (l + ki->block - 1) / ki->block, 1);
    MTLSize threads = MTLSizeMake(ki->threads_x, ki->threads_y, 1);
    for (int r = 0; r < reps; r++)
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:threads];
    [enc endEncoding];

    /* 5. 投入して完了を待つ。完了後に contents から結果を読む */
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(c, bufC.contents, (size_t)l * n * 4);
    return (cb.GPUEndTime - cb.GPUStartTime) / reps;      /* GPU 側の時計（秒） */
    // ANCHOR_END: run
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        const char *dir = getenv("MATMUL_METAL_DIR");
        setup([NSString stringWithFormat:@"%s/matmul.metal", dir ? dir : "."]);

        /* 端数を含む大きさで検証する。simdmat 版は l, n が 32 の倍数、m が 8 の倍数のものだけ */
        static const uint32_t sizes[][3] = {
            { 1, 1, 1 }, { 7, 13, 5 }, { 67, 131, 45 }, { 130, 70, 200 },
            { 32, 8, 32 }, { 64, 40, 96 }, { 128, 72, 160 },
        };
        int ok = 1;
        for (size_t k = 0; k < NKERNELS; k++) {
            int kok = 1;
            for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; s++) {
                uint32_t l = sizes[s][0], m = sizes[s][1], n = sizes[s][2];
                if (kernels[k].multiple > 1 && (l % 32 || n % 32 || m % 8)) continue;
                float *a = malloc((size_t)l * m * 4), *b = malloc((size_t)m * n * 4);
                float *c = malloc((size_t)l * n * 4), *r = malloc((size_t)l * n * 4);
                fill_small_int((size_t)l * m, a, 1);
                fill_small_int((size_t)m * n, b, 2);
                matmul_ref(l, m, n, (float (*)[n])r, (const float (*)[m])a, (const float (*)[n])b);
                run(k, l, m, n, c, a, b, 1);
                if (!exactly_equal((size_t)l * n, c, r)) {
                    printf("# FAIL %s: l=%u m=%u n=%u\n", LABEL(&kernels[k]), l, m, n);
                    kok = 0;
                }
                free(a); free(b); free(c); free(r);
            }
            printf("# check %-24s %s\n", LABEL(&kernels[k]), kok ? "OK" : "FAIL");
            ok &= kok;
        }
        if (!ok) return 1;

        if (argc > 1) printf("n\tkernel\tGFLOP/s\n");
        for (int s = 1; s < argc; s++) {
            uint32_t n = (uint32_t)strtoul(argv[s], NULL, 10);
            float *a = malloc((size_t)n * n * 4), *b = malloc((size_t)n * n * 4), *c = malloc((size_t)n * n * 4);
            fill_random((size_t)n * n, a, 3);
            fill_random((size_t)n * n, b, 4);
            for (size_t k = 0; k < NKERNELS; k++) {
                if (kernels[k].multiple > 1 && n % kernels[k].multiple) continue;
                run(k, n, n, n, c, a, b, 1);                /* 1 回目は捨てる */
                double sec = run(k, n, n, n, c, a, b, 10);
                printf("%u\t%s\t%.1f\n", n, LABEL(&kernels[k]), gemm_gflops(n, sec));
            }
            free(a); free(b); free(c);
        }
    }
    return 0;
}
