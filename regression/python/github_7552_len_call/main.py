# len() of a chr() call counts one code point, including chr(0), not the
# UTF-8 bytes chr() stores (#7552).
n = nondet_int()
__ESBMC_assume(0 <= n and n <= 1114111)
assert len(chr(n)) == 1
assert len(chr(200)) == 1
