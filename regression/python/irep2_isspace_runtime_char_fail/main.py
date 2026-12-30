s: str = "a b"
i: int = nondet_int()
__ESBMC_assume(i >= 0 and i < 3)
assert not s[i].isspace()
