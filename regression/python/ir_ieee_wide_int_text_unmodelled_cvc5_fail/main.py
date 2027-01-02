def square(n: int) -> int:
    return n * n


# The product is not a literal, so its text is refused rather than cut short.
assert len(str(square(2**40))) != 25
