# An index known only at run time is checked against the length of the string.
def past_end(s: str, i: int) -> bool:
    try:
        c = s[i]
    except IndexError:
        return True
    return False


i: int = nondet_int()
__ESBMC_assume(i >= 2 and i < 6)
assert past_end("abc", i)
