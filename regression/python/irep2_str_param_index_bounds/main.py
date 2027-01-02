# s[i] of a str parameter, at and next to both ends.
def raises(s: str, i: int) -> bool:
    try:
        c = s[i]
    except IndexError:
        return True
    return False


def at(s: str, i: int) -> str:
    return s[i]


i: int = nondet_int()
__ESBMC_assume(i >= -5 and i <= 4)
assert raises("abc", i) == (i < -3 or i > 2)
j: int = nondet_int()
__ESBMC_assume(j == -3 or j == 0)
assert at("abc", j) == "a"
