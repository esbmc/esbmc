from esbmc import nondet_float, __ESBMC_assume

x: float = nondet_float()
__ESBMC_assume(x > 0.0 and x < 1e-320)
y = x / 2.0
assert y * 2.0 == x
