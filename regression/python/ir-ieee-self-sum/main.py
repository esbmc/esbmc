x: float = nondet_float()
__ESBMC_assume(x >= 0.0 and x <= 1.0)
w = x + x
assert w >= 0.0
assert w <= 2.0
