# A float is never a member of an integer range; it must not be lowered to
# the integer bounds check, which would accept 1.5 in range(3).
def check(x: float) -> None:
    assert x not in range(3)


check(1.5)
