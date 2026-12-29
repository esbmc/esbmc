# Issue #12324: b = 1e200 squares to inf.
import math

b: float = nondet_float()
__ESBMC_assume(not math.isinf(b) and not math.isnan(b))
y = b ** 2
assert not math.isinf(y)
