from esbmc import nondet_float, __ESBMC_assume

x: float = nondet_float()
__ESBMC_assume(x > 1.0 and x < 1e307)
y = x / 2.0
assert y * 2.0 == x
z = x * 2.0
assert z / 2.0 == x
w = x * 0.25
assert w * 4.0 == x
