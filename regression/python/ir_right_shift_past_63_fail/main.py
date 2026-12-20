from esbmc import nondet_int, __ESBMC_assume

x = nondet_int()
__ESBMC_assume(x >= 0 and x < 1000)
assert (x << 70) >> 70 == x + 1
