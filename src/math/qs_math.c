#include "qs_math.h"

#include "qs_params.h"

int32_t qs_mod_reduce(int64_t value)
{
    int64_t remainder = value % QS_MODULUS;
    if (remainder < 0) {
        remainder += QS_MODULUS;
    }
    return (int32_t)remainder;
}

int32_t qs_mod_add(int64_t left, int64_t right)
{
    return qs_mod_reduce((int64_t)qs_mod_reduce(left) + qs_mod_reduce(right));
}

int32_t qs_mod_sub(int64_t left, int64_t right)
{
    return qs_mod_reduce((int64_t)qs_mod_reduce(left) - qs_mod_reduce(right));
}

int32_t qs_mod_mul(int64_t left, int64_t right)
{
    return qs_mod_reduce((int64_t)qs_mod_reduce(left) * qs_mod_reduce(right));
}
