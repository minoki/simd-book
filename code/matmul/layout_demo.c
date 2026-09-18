/* 5.1.2 C の多次元配列は本当に連続しているのか。要素のアドレスを印字して確かめる */
#include <stddef.h>
#include <stdio.h>

int main(void)
{
    float a[3][4];

    // ANCHOR: rowmajor
    printf("row-major: a[i][j] を i, j の順に\n");
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 4; j++) {
            printf("  a[%d][%d]: offset %2td\n", i, j, (char *)&a[i][j] - (char *)&a[0][0]);
        }
    }
    // ANCHOR_END: rowmajor

    // ANCHOR: colwise
    printf("列方向: a[i][j] を j, i の順に\n");
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < 3; i++) {
            printf("  a[%d][%d]: offset %2td\n", i, j, (char *)&a[i][j] - (char *)&a[0][0]);
        }
    }
    // ANCHOR_END: colwise

    // ANCHOR: ptrarray
    /* float ** は別物。行はどこにあってもよい */
    float row0[4], row1[4], row2[4];
    float *p[3] = {row2, row0, row1};      // 行の並びを入れ替えてみる
    printf("float **: p[i][0] のアドレス\n");
    for (int i = 0; i < 3; i++) {
        printf("  p[%d][0]: offset %td\n", i, (char *)&p[i][0] - (char *)&p[0][0]);
    }
    // ANCHOR_END: ptrarray
    return 0;
}
