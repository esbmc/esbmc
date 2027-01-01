s: str = "a\x1c\x1f"
i: int = nondet_int()
__ESBMC_assume(i >= 0 and i < 3)
assert not s[i].isspace()
