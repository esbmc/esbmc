x: int = nondet_int()
__ESBMC_assume(x > 0 and x < 2**400)
y = float(x) + x * 0.5
assert y > 0.0
