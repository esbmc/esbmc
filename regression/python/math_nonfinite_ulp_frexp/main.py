import math

inf = float("inf")
nan = float("nan")
assert math.ulp(5e-324) == 5e-324
assert math.ulp(0.0) == 5e-324
assert math.ulp(-inf) == inf
assert math.isnan(math.ulp(nan))
assert math.frexp(-inf) == (-inf, 0)
assert math.isnan(math.frexp(nan)[0])
assert math.copysign(1.0, math.frexp(-0.0)[0]) == -1.0
