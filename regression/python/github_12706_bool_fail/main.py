# Issue #12706: True is the exponent 1, and 2 ** 53 + 1 is odd.
def even(x: int, b: bool) -> bool:
    return x ** b % 2 == 0


assert even(9007199254740993, True)
