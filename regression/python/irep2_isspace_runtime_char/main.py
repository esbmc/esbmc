s: str = "a b"
i: int = nondet_int()
__ESBMC_assume(i >= 0 and i < 3)
assert s[i].isspace() == (i == 1)
