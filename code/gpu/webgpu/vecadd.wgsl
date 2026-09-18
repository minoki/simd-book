// 9.2 ベクトル加算の WGSL 版。ループ 1 回分の中身だけを書く
// ANCHOR: vecadd
@group(0) @binding(0) var<storage, read>       a : array<f32>;
@group(0) @binding(1) var<storage, read>       b : array<f32>;
@group(0) @binding(2) var<storage, read_write> c : array<f32>;

@compute @workgroup_size(64)
fn vecadd(@builtin(global_invocation_id) gid : vec3<u32>) {
    let i = gid.x;                   // 自分は何番目の起動か
    if (i < arrayLength(&a)) {       // 端数：範囲外の起動を弾く
        c[i] = a[i] + b[i];
    }
}
// ANCHOR_END: vecadd
