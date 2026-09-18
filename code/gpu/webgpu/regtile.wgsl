// 10.3 レジスタタイリング。16 × 16 の workgroup が C の 64 × 64 を担当し、
// 1 invocation が TM × TN = 4 × 4 個の出力をレジスタに持つ
struct Dims { l : u32, m : u32, n : u32 }

@group(0) @binding(0) var<storage, read>       a    : array<f32>;   // l × m
@group(0) @binding(1) var<storage, read>       b    : array<f32>;   // m × n
@group(0) @binding(2) var<storage, read_write> c    : array<f32>;   // l × n
@group(0) @binding(3) var<uniform>             dims : Dims;

// ANCHOR: kernel
const BM = 64u;     // workgroup が担当する C の行数
const BN = 64u;     // 列数
const BK = 16u;     // k 方向に一度に共有メモリへ運ぶ幅
const TM = 4u;      // 1 invocation が担当する行数
const TN = 4u;      // 列数

var<workgroup> As : array<array<f32, BK>, BM>;   // A の BM × BK
var<workgroup> Bs : array<array<f32, BN>, BK>;   // B の BK × BN

fn load_a(r : u32, k : u32) -> f32 {
    if (r < dims.l && k < dims.m) { return a[r * dims.m + k]; }
    return 0.0;
}

fn load_b(k : u32, col : u32) -> f32 {
    if (k < dims.m && col < dims.n) { return b[k * dims.n + col]; }
    return 0.0;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid : vec3<u32>,
        @builtin(local_invocation_id) lid : vec3<u32>,
        @builtin(local_invocation_index) tid : u32) {
    let row0 = wid.y * BM;
    let col0 = wid.x * BN;
    var acc : array<array<f32, TN>, TM>;            // 0 で初期化される
    for (var kt = 0u; kt < dims.m; kt += BK) {
        // BM × BK と BK × BN をそれぞれ 1024 要素、256 invocation で 4 要素ずつ運ぶ
        for (var r = 0u; r < 4u; r++) {
            let idx = tid + 256u * r;
            As[idx / BK][idx % BK] = load_a(row0 + idx / BK, kt + idx % BK);
            Bs[idx / BN][idx % BN] = load_b(kt + idx / BN, col0 + idx % BN);
        }
        workgroupBarrier();
        for (var k = 0u; k < BK; k++) {
            // 担当する行と列は 16 おき。共有メモリの隣り合う列を隣の invocation が読む
            var av : array<f32, TM>;
            var bv : array<f32, TN>;
            for (var i = 0u; i < TM; i++) { av[i] = As[lid.y + 16u * i][k]; }
            for (var j = 0u; j < TN; j++) { bv[j] = Bs[k][lid.x + 16u * j]; }
            for (var i = 0u; i < TM; i++) {
                for (var j = 0u; j < TN; j++) {
                    acc[i][j] += av[i] * bv[j];     // TM × TN 回の積和に、読み出しは TM + TN 回
                }
            }
        }
        workgroupBarrier();
    }
    for (var i = 0u; i < TM; i++) {
        for (var j = 0u; j < TN; j++) {
            let r = row0 + lid.y + 16u * i;
            let col = col0 + lid.x + 16u * j;
            if (r < dims.l && col < dims.n) { c[r * dims.n + col] = acc[i][j]; }
        }
    }
}
// ANCHOR_END: kernel
