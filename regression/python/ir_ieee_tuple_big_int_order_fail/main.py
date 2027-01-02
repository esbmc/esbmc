# 2**64 - 1 < 2**64, although both round to the same float.
def check(a: int, b: int) -> None:
    assert not (a, b) < (2**64, 1)


check(2**64 - 1, 1)
