# len(chr(n)) is 1, not the 2 bytes UTF-8 gives for 128 <= n <= 255 (#7552).
n = nondet_int()
__ESBMC_assume(128 <= n and n <= 255)
assert len(chr(n)) == 2
