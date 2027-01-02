# s[i] of a str of known length, at and next to both ends.
def raises(i: int) -> bool:
    s = "abc"
    try:
        c = s[i]
    except IndexError:
        return True
    return False


s = "abc"
i: int = nondet_int()
__ESBMC_assume(i >= -5 and i <= 4)
assert raises(i) == (i < -3 or i > 2)
j: int = nondet_int()
__ESBMC_assume(j == -3 or j == 0)
assert s[j] == "a"
