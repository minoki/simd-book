// 10.1 素朴なカーネル。1 invocation が C の 1 要素を担当する
struct Dims { l : u32, m : u32, n : u32 }

@group(0) @binding(0) var<storage, read>       a    : array<f32>;   // l × m
@group(0) @binding(1) var<storage, read>       b    : array<f32>;   // m × n
@group(0) @binding(2) var<storage, read_write> c    : array<f32>;   // l × n
@group(0) @binding(3) var<uniform>             dims : Dims;

// ANCHOR: kernel
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let row = gid.y;
    let col = gid.x;
    if (row >= dims.l || col >= dims.n) {
        return;
    }
    var acc = 0.0;
    for (var k = 0u; k < dims.m; k++) {
        acc += a[row * dims.m + k] * b[k * dims.n + col];
    }
    c[row * dims.n + col] = acc;
}
// ANCHOR_END: kernel
