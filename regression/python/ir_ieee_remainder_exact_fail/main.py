import math

x: float = nondet_float()
__ESBMC_assume(-100.0 <= x <= 100.0)

r: float = math.remainder(x, 4.0)
# x = 2.0 is a tie that rounds to the even quotient 0, so r == 2.0
assert r < 2.0
