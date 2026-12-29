from esbmc import nondet_float, __ESBMC_assume
a = nondet_float()
b = nondet_float()
__ESBMC_assume(0.0 <= a and a <= b and b <= 1e300)
m = (a + b) / 2.0
assert a <= m and m <= b
