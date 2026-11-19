/* 境界を揃えた領域の確保と解放。
 * Windows（UCRT）には aligned_alloc がないので _aligned_malloc を使う。
 * こちらで確保したものは free ではなく _aligned_free で解放しなければならない。 */
#ifndef SIMDBOOK_ALIGNED_H
#define SIMDBOOK_ALIGNED_H

#include <stddef.h>
#include <stdlib.h>
#if defined(_WIN32)
#include <malloc.h>
#endif

/* bytes は align の倍数であること（aligned_alloc の決まり） */
static inline void *alloc_aligned(size_t align, size_t bytes)
{
#if defined(_WIN32)
    return _aligned_malloc(bytes, align);
#else
    return aligned_alloc(align, bytes);
#endif
}

static inline void free_aligned(void *p)
{
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

#endif
