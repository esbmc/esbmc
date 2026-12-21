from esbmc import nondet_int, __ESBMC_assume

x: int = nondet_int()
__ESBMC_assume(x > 0 and x < 100)
assert x / x == 1.0
