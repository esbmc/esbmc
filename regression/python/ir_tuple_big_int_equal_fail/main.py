# 2**70 and 2**70 + 1 differ, although both round to the same float.
def check(a: int, b: int) -> None:
    assert (a, b) == (2**70 + 1, 1)


check(2**70, 1)
