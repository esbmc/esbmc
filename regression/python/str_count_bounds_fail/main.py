s = "abcb"
start: int = nondet_int()
__ESBMC_assume(start == 2)
# Only "cb" is searched, so the count is 1; the bound must not be ignored.
assert s.count("b", start) == 2
