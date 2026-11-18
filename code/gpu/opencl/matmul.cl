/* 10.4 OpenCL C のカーネル。構造と変数名は WGSL 版（../webgpu の naive.wgsl など）とそろえてある */

// ANCHOR: naive
__kernel void naive(uint l, uint m, uint n,
                    __global float *c, __global const float *a, __global const float *b)
{
    uint row = get_global_id(1);
    uint col = get_global_id(0);
    if (row >= l || col >= n)
        return;
    float acc = 0.0f;
    for (uint k = 0; k < m; k++)
        acc += a[row * m + k] * b[k * n + col];
    c[row * n + col] = acc;
}
// ANCHOR_END: naive

// ANCHOR: tiled
#define TILE 16

__kernel __attribute__((reqd_work_group_size(TILE, TILE, 1)))
void tiled(uint l, uint m, uint n,
           __global float *c, __global const float *a, __global const float *b)
{
    __local float As[TILE][TILE];       /* OpenCL の __local は workgroup 共有メモリ */
    __local float Bs[TILE][TILE];
    uint row = get_global_id(1), col = get_global_id(0);
    uint tx = get_local_id(0), ty = get_local_id(1);
    float acc = 0.0f;
    for (uint kt = 0; kt < m; kt += TILE) {
        As[ty][tx] = (row < l && kt + tx < m) ? a[row * m + kt + tx] : 0.0f;
        Bs[ty][tx] = (kt + ty < m && col < n) ? b[(kt + ty) * n + col] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint k = 0; k < TILE; k++)
            acc += As[ty][k] * Bs[k][tx];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < l && col < n)
        c[row * n + col] = acc;
}
// ANCHOR_END: tiled

// ANCHOR: regtile
/* TM × TN は -DTM=2 などで変えられる（10.3節の表10-4）。workgroup は 16 × 16 のまま */
#ifndef TM
#define TM 4
#endif
#define TN TM
#define BM (16 * TM)
#define BN (16 * TN)
#define BK 16

__kernel __attribute__((reqd_work_group_size(16, 16, 1)))
void regtile(uint l, uint m, uint n,
             __global float *c, __global const float *a, __global const float *b)
{
    __local float As[BM][BK];
    __local float Bs[BK][BN];
    uint row0 = get_group_id(1) * BM, col0 = get_group_id(0) * BN;
    uint tx = get_local_id(0), ty = get_local_id(1), tid = ty * 16 + tx;
    float acc[TM][TN] = { { 0.0f } };
    for (uint kt = 0; kt < m; kt += BK) {
        for (uint r = 0; r < BM * BK / 256; r++) {    /* BM = BN なので B も同じ回数 */
            uint idx = tid + 256 * r;
            uint ar = row0 + idx / BK, ak = kt + idx % BK;
            As[idx / BK][idx % BK] = (ar < l && ak < m) ? a[ar * m + ak] : 0.0f;
            uint bk = kt + idx / BN, bc = col0 + idx % BN;
            Bs[idx / BN][idx % BN] = (bk < m && bc < n) ? b[bk * n + bc] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint k = 0; k < BK; k++) {
            float av[TM], bv[TN];
            for (uint i = 0; i < TM; i++) av[i] = As[ty + 16 * i][k];
            for (uint j = 0; j < TN; j++) bv[j] = Bs[k][tx + 16 * j];
            for (uint i = 0; i < TM; i++)
                for (uint j = 0; j < TN; j++)
                    acc[i][j] += av[i] * bv[j];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (uint i = 0; i < TM; i++)
        for (uint j = 0; j < TN; j++) {
            uint r = row0 + ty + 16 * i, cc = col0 + tx + 16 * j;
            if (r < l && cc < n)
                c[r * n + cc] = acc[i][j];
        }
}
// ANCHOR_END: regtile
