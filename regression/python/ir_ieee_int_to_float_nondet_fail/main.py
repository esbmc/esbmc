x: int = nondet_int()
__ESBMC_assume(x > 2**400)
y = x * 0.5
assert y > 0.0
