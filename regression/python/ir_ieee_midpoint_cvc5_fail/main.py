from esbmc import nondet_float, __ESBMC_assume
a = nondet_float()
b = nondet_float()
__ESBMC_assume(1.0 <= a and a < b and b <= 2.0)
m = (a + b) / 2.0  # equals a or b when they are adjacent
assert a < m and m < b
