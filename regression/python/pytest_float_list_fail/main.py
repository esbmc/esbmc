v = nondet_list(nondet_float)
__ESBMC_assume(len(v) == 1)
__ESBMC_assume(v[0] == float.fromhex('0x1.bffffffffffc0p-1'))
assert v[0] != 0.8749999999999929
