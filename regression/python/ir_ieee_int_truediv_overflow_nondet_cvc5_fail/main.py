x: int = nondet_int()
__ESBMC_assume(x > 2**400)
assert x / 7 >= 0.0
