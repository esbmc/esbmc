from esbmc import nondet_float, __ESBMC_assume

x: float = nondet_float()
__ESBMC_assume(x > 1e308 and x < 1.7976931348623157e308)
y = x * 2.0
assert y / 2.0 == x
