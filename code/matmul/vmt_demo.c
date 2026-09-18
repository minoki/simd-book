/* 5.1.3 可変長修飾型の生成コードが、手書きのアドレス計算と同じになることを確かめる */
#include <stddef.h>

// ANCHOR: vmt
float get_vmt(size_t l, size_t n, const float c[l][n], size_t i, size_t j)
{
    return c[i][j];
}

float get_flat(size_t l, size_t n, const float *c, size_t i, size_t j)
{
    return c[i * n + j];
}
// ANCHOR_END: vmt
