x: int = nondet_int()
m: int = nondet_int()
__ESBMC_assume(x > 0 and x < 2**400)
__ESBMC_assume(m > 0)
assert x / m >= 0.0
