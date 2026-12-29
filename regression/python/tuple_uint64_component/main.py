# A tuple compares a uint64 component with an int one by exact value.
class uint64(int):
    pass


def check(a: uint64, b: int) -> None:
    assert (a, 1) != (b, 1)
    assert (b, 1) < (a, 1)
    assert (a, 1) > (-1, 1)


check(uint64(2**53 + 1), 2**53)
