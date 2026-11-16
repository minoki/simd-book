// 検証専用：matmul.metal の simdmat カーネルを、代用品の <metal_stdlib> の上で
// threadgroup × SIMD-group ごとに 1 回ずつ呼び、参照実装と比べる。
// ビルド: g++ -std=c++17 -w -I . simd_check.cpp（code/gpu/metal/emul で）
#include "../matmul.metal"
#include <cstdio>
#include <cstdlib>
#include <vector>

int main()
{
    const uint sizes[][3] = { { 32, 8, 32 }, { 64, 40, 96 }, { 128, 72, 160 } };
    int ok = 1;
    for (auto &s : sizes) {
        uint l = s[0], m = s[1], n = s[2];
        std::vector<float> a(l * m), b(m * n), c(l * n, -1.0f), r(l * n, 0.0f);
        unsigned st = 1;
        for (auto &x : a) { st = st * 1664525u + 1013904223u; x = (float)((int)(st >> 28) - 8); }
        for (auto &x : b) { st = st * 1664525u + 1013904223u; x = (float)((int)(st >> 28) - 8); }
        for (uint i = 0; i < l; i++)
            for (uint k = 0; k < m; k++)
                for (uint j = 0; j < n; j++) r[i * n + j] += a[i * m + k] * b[k * n + j];
        Dims d = { l, m, n };
        for (uint wy = 0; wy < l / 32; wy++)
            for (uint wx = 0; wx < n / 32; wx++)
                for (uint sg = 0; sg < 4; sg++)
                    simdmat(a.data(), b.data(), c.data(), d, uint2{ wx, wy }, sg);
        int same = std::memcmp(c.data(), r.data(), c.size() * 4) == 0;
        std::printf("# simdmat l=%u m=%u n=%u %s\n", l, m, n, same ? "OK" : "FAIL");
        ok &= same;
    }
    return ok ? 0 : 1;
}
