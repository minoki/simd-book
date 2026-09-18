// 10.2 workgroup 共有メモリによるタイリング。TILE × TILE の workgroup が C の TILE × TILE を担当する
struct Dims { l : u32, m : u32, n : u32 }

@group(0) @binding(0) var<storage, read>       a    : array<f32>;   // l × m
@group(0) @binding(1) var<storage, read>       b    : array<f32>;   // m × n
@group(0) @binding(2) var<storage, read_write> c    : array<f32>;   // l × n
@group(0) @binding(3) var<uniform>             dims : Dims;

// ANCHOR: kernel
const TILE = 16u;
var<workgroup> As : array<array<f32, TILE>, TILE>;
var<workgroup> Bs : array<array<f32, TILE>, TILE>;

@compute @workgroup_size(TILE, TILE)
fn main(@builtin(global_invocation_id) gid : vec3<u32>,
        @builtin(local_invocation_id) lid : vec3<u32>) {
    let row = gid.y;
    let col = gid.x;
    let tx = lid.x;
    let ty = lid.y;
    var acc = 0.0;
    for (var kt = 0u; kt < dims.m; kt += TILE) {
        // 全員で A と B のタイルを 1 要素ずつ共有メモリに運ぶ。はみ出しは 0 で埋める
        As[ty][tx] = 0.0;
        if (row < dims.l && kt + tx < dims.m) {
            As[ty][tx] = a[row * dims.m + kt + tx];
        }
        Bs[ty][tx] = 0.0;
        if (kt + ty < dims.m && col < dims.n) {
            Bs[ty][tx] = b[(kt + ty) * dims.n + col];
        }
        workgroupBarrier();             // 全員が運び終わるまで待つ
        for (var k = 0u; k < TILE; k++) {
            acc += As[ty][k] * Bs[k][tx];
        }
        workgroupBarrier();             // 全員が使い終わるまで次のタイルで上書きしない
    }
    if (row < dims.l && col < dims.n) {
        c[row * dims.n + col] = acc;
    }
}
// ANCHOR_END: kernel
