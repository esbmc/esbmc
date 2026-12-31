# Issue #12706: pow() of two ints is the ** operator.
def even(n: int) -> bool:
    return pow(3, n) % 2 == 0


assert even(34)
