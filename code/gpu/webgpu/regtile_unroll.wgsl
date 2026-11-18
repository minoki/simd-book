// 10.5 regtile.wgsl の内側のループを手で展開した版。アキュムレータを vec4 の変数 4 つに持つ。
// naga（Firefox の wgpu）は for を「回数の上限を数える while(true)」に書き換えるので、
// Metal のコンパイラがループを展開できず、acc[i][j] がレジスタに載らないようだった
struct Dims { l : u32, m : u32, n : u32 }

@group(0) @binding(0) var<storage, read>       a    : array<f32>;   // l × m
@group(0) @binding(1) var<storage, read>       b    : array<f32>;   // m × n
@group(0) @binding(2) var<storage, read_write> c    : array<f32>;   // l × n
@group(0) @binding(3) var<uniform>             dims : Dims;

// ANCHOR: kernel
const BM = 64u;
const BN = 64u;
const BK = 16u;

var<workgroup> As : array<array<f32, BK>, BM>;
var<workgroup> Bs : array<array<f32, BN>, BK>;

fn load_a(r : u32, k : u32) -> f32 {
    if (r < dims.l && k < dims.m) { return a[r * dims.m + k]; }
    return 0.0;
}

fn load_b(k : u32, col : u32) -> f32 {
    if (k < dims.m && col < dims.n) { return b[k * dims.n + col]; }
    return 0.0;
}

// C の 1 行のうち、16 おきの 4 列を書き込む
fn store_row(r : u32, col : u32, v : vec4<f32>) {
    if (r >= dims.l) { return; }
    for (var j = 0u; j < 4u; j++) {
        if (col + 16u * j < dims.n) { c[r * dims.n + col + 16u * j] = v[j]; }
    }
}

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid : vec3<u32>,
        @builtin(local_invocation_id) lid : vec3<u32>,
        @builtin(local_invocation_index) tid : u32) {
    let row0 = wid.y * BM;
    let col0 = wid.x * BN;
    var acc0 = vec4<f32>();     // 担当する 4 行それぞれの、16 おきの 4 列
    var acc1 = vec4<f32>();
    var acc2 = vec4<f32>();
    var acc3 = vec4<f32>();
    for (var kt = 0u; kt < dims.m; kt += BK) {
        for (var r = 0u; r < 4u; r++) {
            let idx = tid + 256u * r;
            As[idx / BK][idx % BK] = load_a(row0 + idx / BK, kt + idx % BK);
            Bs[idx / BN][idx % BN] = load_b(kt + idx / BN, col0 + idx % BN);
        }
        workgroupBarrier();
        // ANCHOR: inner
        for (var k = 0u; k < BK; k++) {
            let bv = vec4<f32>(Bs[k][lid.x], Bs[k][lid.x + 16u], Bs[k][lid.x + 32u], Bs[k][lid.x + 48u]);
            acc0 += As[lid.y][k] * bv;
            acc1 += As[lid.y + 16u][k] * bv;
            acc2 += As[lid.y + 32u][k] * bv;
            acc3 += As[lid.y + 48u][k] * bv;
        }
        // ANCHOR_END: inner
        workgroupBarrier();
    }
    store_row(row0 + lid.y, col0 + lid.x, acc0);
    store_row(row0 + lid.y + 16u, col0 + lid.x, acc1);
    store_row(row0 + lid.y + 32u, col0 + lid.x, acc2);
    store_row(row0 + lid.y + 48u, col0 + lid.x, acc3);
}
// ANCHOR_END: kernel
