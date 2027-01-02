import math

y = nondet_float()
x = nondet_float()
__ESBMC_assume(1.0 <= y <= 4.0)
__ESBMC_assume(1.0 <= x <= 4.0)

right = math.atan2(y, x)
left = math.atan2(y, -x)
if y >= x:
    assert 0.78 < right < 1.58
    assert 1.57 < left < 2.36
else:
    assert 0.0 <= right < 0.79
    assert 2.35 < left < 3.15
assert -1.58 < math.atan2(-y, x) <= 0.0
