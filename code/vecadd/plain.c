/* 4.1 plain C と自動ベクトル化 */
#include <stddef.h>
#include "check.h"

// ANCHOR: vecadd
void vecadd(size_t n, float c[restrict n], const float a[restrict n], const float b[restrict n])
{
    for (size_t i = 0; i < n; i++) {
        c[i] = a[i] + b[i];
    }
}
// ANCHOR_END: vecadd

// ANCHOR: norestrict
void vecadd_norestrict(size_t n, float c[n], const float a[n], const float b[n])
{
    for (size_t i = 0; i < n; i++) {
        c[i] = a[i] + b[i];
    }
}
// ANCHOR_END: norestrict

int main(void)
{
    return check_vecadd("plain", vecadd) | check_vecadd("norestrict", vecadd_norestrict);
}
