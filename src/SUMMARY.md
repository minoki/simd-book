# Summary

[はじめに](./introduction.md)

# 第I部 並列計算とSIMDの基礎

- [並列計算の考え方](./part1/parallelism.md)
- [SIMDの基礎](./part1/simd-basics.md)
- [各アーキテクチャのSIMD拡張](./part1/simd-isa.md)
- [CからSIMD命令を使う](./part1/simd-from-c.md)

# 第II部 CPUによる行列乗算

- [行列乗算の方針](./part2/matmul-strategy.md)
- [行列乗算の実装例](./part2/matmul-impl.md)
- [行列乗算向け命令セット拡張](./part2/matmul-isa.md)
- [行列アクセラレータ：AMX / ACE / SME / IME](./part2/matrix-accelerators.md)

# 第III部 GPUによる行列乗算

- [GPU概要](./part3/gpu-overview.md)
- [GPUを使った行列乗算](./part3/matmul-gpu.md)

# 第IV部 おわりに

- [プログラミング言語から見たSIMD](./part4/language-design.md)
- [アクセラレータの時代のSIMD](./part4/role-of-simd.md)

# 付録

- [ビルドと実行環境](./appendix/build.md)
- [ベンチマークの取り方](./appendix/benchmark.md)
- [用語対応表](./appendix/glossary.md)
- [参考文献](./appendix/references.md)
