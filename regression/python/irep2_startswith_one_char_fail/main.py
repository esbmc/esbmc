s: str = nondet_str()
__ESBMC_assume(len(s) == 3 and s[0] == "a")
assert not s.startswith("a")
