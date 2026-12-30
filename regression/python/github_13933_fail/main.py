# A timeout that lands while Z3 is solving after a violation must end the run (#13933).
x: int = nondet_int()
y: int = nondet_int()
__ESBMC_assume(1 < x and x < 4294967296)
__ESBMC_assume(1 < y and y < 2147483648)
assert x != 2
assert x * y != 6521908894648437971  # 3037000493 * 2147483647
