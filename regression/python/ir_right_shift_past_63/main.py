from esbmc import nondet_int, __ESBMC_assume

x = nondet_int()
__ESBMC_assume(x >= 0 and x < 1000)
assert (x << 70) >> 70 == x
assert x >> 70 == 0
assert ((x << 80) + 5) >> 70 == x * 1024
assert (-((x + 1) << 80) - 1) >> 70 == -(x + 1) * 1024 - 1
