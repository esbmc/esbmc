from esbmc import nondet_float, __ESBMC_assume

x: float = nondet_float()
__ESBMC_assume(x == x)
assert x / 2.0 == x * 0.25
