import math

x: float = nondet_float()
__ESBMC_assume(x == 0.0)
assert math.copysign(1.0, x) > 0.0
