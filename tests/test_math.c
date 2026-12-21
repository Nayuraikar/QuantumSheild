#include "qs_math.h"
#include "qs_params.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int check(const char *name, int32_t actual, int32_t expected)
{
    if (actual != expected) {
        fprintf(stderr, "%s: got %" PRId32 ", expected %" PRId32 "\n", name, actual, expected);
        return 1;
    }
    return 0;
}

int main(void)
{
    int failures = 0;
    failures += check("reduce zero", qs_mod_reduce(0), 0);
    failures += check("reduce modulus", qs_mod_reduce(QS_MODULUS), 0);
    failures += check("reduce negative", qs_mod_reduce(-1), QS_MODULUS - 1);
    failures += check("reduce min int64", qs_mod_reduce(INT64_MIN), 1835);
    failures += check("reduce large", qs_mod_reduce(INT64_MAX), 1493);
    failures += check("add wrap", qs_mod_add(QS_MODULUS - 1, 1), 0);
    failures += check("add negative", qs_mod_add(-1, 1), 0);
    failures += check("add arbitrary", qs_mod_add(5000, -4000), 1000);
    failures += check("subtract wrap", qs_mod_sub(0, 1), QS_MODULUS - 1);
    failures += check("subtract negatives", qs_mod_sub(-2, -5), 3);
    failures += check("multiply zero", qs_mod_mul(INT64_MIN, 0), 0);
    failures += check("multiply boundary", qs_mod_mul(QS_MODULUS - 1, QS_MODULUS - 1), 1);
    failures += check("multiply negative", qs_mod_mul(-2, 3), QS_MODULUS - 6);

    if (failures != 0) {
        fprintf(stderr, "%d arithmetic check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    puts("All modular arithmetic checks passed.");
    return EXIT_SUCCESS;
}
