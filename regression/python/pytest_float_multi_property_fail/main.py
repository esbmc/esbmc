x: float = nondet_float()
__ESBMC_assume(x == float.fromhex('0x1.bffffffffffc0p-1'))
assert x != 0.8749999999999929
