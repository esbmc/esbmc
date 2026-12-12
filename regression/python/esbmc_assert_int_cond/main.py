from esbmc import nondet_int, __ESBMC_assume, __ESBMC_assert

x: int = nondet_int()
__ESBMC_assume(x)
__ESBMC_assert(x, "x is nonzero")
