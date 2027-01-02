import math

y = nondet_float()
x = nondet_float()
__ESBMC_assume(1.0 <= y <= 4.0)
__ESBMC_assume(1.0 <= x <= 4.0)

assert math.atan2(y, x) < 0.79
