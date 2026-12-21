#ifndef QS_MATH_H
#define QS_MATH_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Return the canonical representative in [0, 3329). */
int32_t qs_mod_reduce(int64_t value);
int32_t qs_mod_add(int64_t left, int64_t right);
int32_t qs_mod_sub(int64_t left, int64_t right);
int32_t qs_mod_mul(int64_t left, int64_t right);

#ifdef __cplusplus
}
#endif

#endif
