第3章のコード。シグネチャは可変長修飾型でサイズを先頭に置く:

```c
void vecadd(size_t n, float c[restrict n], const float a[restrict n], const float b[restrict n]);
float sum(size_t n, const float a[n]);
```


- `plain.c` ：plain C と自動ベクトル化 (3.1)
- `x86.c`   ：SSE / AVX / AVX-512 intrinsics (3.2)
- `neon.c`  ：NEON intrinsics (3.3)
- `sve.c`   ：SVE intrinsics (3.4)
- `rvv.c`   ：RVV intrinsics (3.5)
- `gnuvec.c`：GNU ベクトル拡張 (3.6)
- `sum.c`   ：総和 (reduction)。アキュムレータ本数 1/2/4/8/16 を書き分ける (3.7)
