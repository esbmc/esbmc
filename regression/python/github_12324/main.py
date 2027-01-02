# Issue #12324: float ** 2 must not need the full pow model.
import math

b: float = nondet_float()
__ESBMC_assume(not math.isnan(b) and abs(b) < 1e100)
y = b ** 2
assert not math.isinf(y)
assert y >= 0.0
