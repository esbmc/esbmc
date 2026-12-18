from esbmc import nondet_int, __ESBMC_assume

n: int = nondet_int()
__ESBMC_assume(n > 0 and n < 100)
assert n / 2 * 2 == n + 1
