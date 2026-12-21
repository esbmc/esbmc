n: int = nondet_int()
__ESBMC_assume(n > 2 and n < 100)
r = range(n)
assert r[2] == 2
assert r[-1] == n - 1
