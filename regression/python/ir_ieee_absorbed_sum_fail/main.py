from esbmc import nondet_float, __ESBMC_assume
x = nondet_float()
__ESBMC_assume(x >= 1.0 and x <= 2.0)
assert x + 1e-20 != x
