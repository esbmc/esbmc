# sum() adds the code points of the upper-case characters only (#11092).
def upper_sum(s: str) -> int:
    return sum(ord(c) for c in s if c.isupper())


assert upper_sum("aBC") == 230
