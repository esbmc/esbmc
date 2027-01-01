total = nondet_int()
__ESBMC_assume(total >= 0 and total <= 4)
assert total != 3
