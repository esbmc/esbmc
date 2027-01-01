# str counts the separators \x1c to \x1f as whitespace, which C does not.
s: str = "a\x1c\x1f"
i: int = nondet_int()
__ESBMC_assume(i >= 0 and i < 3)
assert s[i].isspace() == (i > 0)
