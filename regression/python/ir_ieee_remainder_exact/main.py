import math

x: float = nondet_float()
__ESBMC_assume(-100.0 <= x <= 100.0)

r: float = math.remainder(x, 4.0)
assert -2.0 <= r <= 2.0

assert math.remainder(10.0, 4.0) == 2.0
assert math.remainder(-10.0, 4.0) == -2.0
assert math.remainder(6.0, 4.0) == -2.0
