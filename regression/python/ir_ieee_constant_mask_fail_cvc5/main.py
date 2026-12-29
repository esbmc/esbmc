a: int = nondet_int()
__ESBMC_assume(a > 2**64)
assert (a | 1) >= a
assert (a & 0x70) != 0x30
