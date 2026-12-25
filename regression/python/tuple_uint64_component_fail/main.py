# 2**53 + 1 and 2**53 differ, although both round to the same float.
class uint64(int):
    pass


def check(a: uint64, b: int) -> None:
    assert (a, 1) == (b, 1)


check(uint64(2**53 + 1), 2**53)
