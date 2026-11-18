// 10.6 MSL のカーネル。構造と変数名は WGSL 版（../webgpu の naive.wgsl など）とそろえてある。
// バッファの番号も同じ：0 = a（l × m）、1 = b（m × n）、2 = c（l × n）、3 = 大きさ
#include <metal_stdlib>
using namespace metal;

struct Dims { uint l, m, n; };

// ANCHOR: naive
kernel void naive(device const float *a [[buffer(0)]],
                  device const float *b [[buffer(1)]],
                  device float *c       [[buffer(2)]],
                  constant Dims &d      [[buffer(3)]],
                  uint2 gid [[thread_position_in_grid]])
{
    uint row = gid.y, col = gid.x;
    if (row >= d.l || col >= d.n)
        return;
    float acc = 0.0f;
    for (uint k = 0; k < d.m; k++)
        acc += a[row * d.m + k] * b[k * d.n + col];
    c[row * d.n + col] = acc;
}
// ANCHOR_END: naive

// ANCHOR: tiled
constant constexpr uint TILE = 16;

kernel void tiled(device const float *a [[buffer(0)]],
                  device const float *b [[buffer(1)]],
                  device float *c       [[buffer(2)]],
                  constant Dims &d      [[buffer(3)]],
                  uint2 gid [[thread_position_in_grid]],
                  uint2 lid [[thread_position_in_threadgroup]])
{
    threadgroup float As[TILE][TILE];       // Metal では threadgroup が workgroup 共有メモリ
    threadgroup float Bs[TILE][TILE];
    uint row = gid.y, col = gid.x, tx = lid.x, ty = lid.y;
    float acc = 0.0f;
    for (uint kt = 0; kt < d.m; kt += TILE) {
        As[ty][tx] = (row < d.l && kt + tx < d.m) ? a[row * d.m + kt + tx] : 0.0f;
        Bs[ty][tx] = (kt + ty < d.m && col < d.n) ? b[(kt + ty) * d.n + col] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < TILE; k++)
            acc += As[ty][k] * Bs[k][tx];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < d.l && col < d.n)
        c[row * d.n + col] = acc;
}
// ANCHOR_END: tiled

// ANCHOR: regtile
// TM × TN は、ホストが preprocessorMacros で TM を与えて変える（10.3節の表10-4）
#ifndef TM
#define TM 4
#endif
constant constexpr uint TN = TM, BM = 16 * TM, BN = 16 * TN, BK = 16;

kernel void regtile(device const float *a [[buffer(0)]],
                    device const float *b [[buffer(1)]],
                    device float *c       [[buffer(2)]],
                    constant Dims &d      [[buffer(3)]],
                    uint2 wid [[threadgroup_position_in_grid]],
                    uint2 lid [[thread_position_in_threadgroup]],
                    uint tid  [[thread_index_in_threadgroup]])
{
    threadgroup float As[BM][BK];
    threadgroup float Bs[BK][BN];
    uint row0 = wid.y * BM, col0 = wid.x * BN;
    float acc[TM][TN] = {};
    for (uint kt = 0; kt < d.m; kt += BK) {
        for (uint r = 0; r < BM * BK / 256; r++) {    // BM = BN なので B も同じ回数
            uint idx = tid + 256 * r;
            uint ar = row0 + idx / BK, ak = kt + idx % BK;
            As[idx / BK][idx % BK] = (ar < d.l && ak < d.m) ? a[ar * d.m + ak] : 0.0f;
            uint bk = kt + idx / BN, bc = col0 + idx % BN;
            Bs[idx / BN][idx % BN] = (bk < d.m && bc < d.n) ? b[bk * d.n + bc] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < BK; k++) {
            float av[TM], bv[TN];
            for (uint i = 0; i < TM; i++) av[i] = As[lid.y + 16 * i][k];
            for (uint j = 0; j < TN; j++) bv[j] = Bs[k][lid.x + 16 * j];
            for (uint i = 0; i < TM; i++)
                for (uint j = 0; j < TN; j++)
                    acc[i][j] += av[i] * bv[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < TM; i++)
        for (uint j = 0; j < TN; j++) {
            uint r = row0 + lid.y + 16 * i, cc = col0 + lid.x + 16 * j;
            if (r < d.l && cc < d.n)
                c[r * d.n + cc] = acc[i][j];
        }
}
// ANCHOR_END: regtile

// ANCHOR: simd
// simdgroup_matrix 版。threadgroup は SIMD-group 4 つ（128 スレッド）で C の 32 × 32 を担当し、
// SIMD-group 1 つが 16 × 16（8 × 8 の行列 2 × 2 枚）を受け持つ。
// l と n は 32 の倍数、m は 8 の倍数を仮定する
kernel void simdmat(device const float *a [[buffer(0)]],
                    device const float *b [[buffer(1)]],
                    device float *c       [[buffer(2)]],
                    constant Dims &d      [[buffer(3)]],
                    uint2 wid [[threadgroup_position_in_grid]],
                    uint sgid [[simdgroup_index_in_threadgroup]])
{
    uint row0 = wid.y * 32 + (sgid / 2) * 16;
    uint col0 = wid.x * 32 + (sgid % 2) * 16;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = 0; k < d.m; k += 8) {
        simdgroup_float8x8 ma[2], mb[2];
        // SIMD-group の 32 スレッドが協力して、行の間隔 m（A）、n（B）の 8 × 8 を読む
        for (uint i = 0; i < 2; i++) simdgroup_load(ma[i], a + (row0 + 8 * i) * d.m + k, d.m);
        for (uint j = 0; j < 2; j++) simdgroup_load(mb[j], b + k * d.n + col0 + 8 * j, d.n);
        for (uint i = 0; i < 2; i++)
            for (uint j = 0; j < 2; j++)
                simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
    }
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++)
            simdgroup_store(acc[i][j], c + (row0 + 8 * i) * d.n + col0 + 8 * j, d.n);
}
// ANCHOR_END: simd
