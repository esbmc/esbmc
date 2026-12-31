# An int bound to a range longer than the unwind bound is decided
# arithmetically, so the membership test never builds the range's elements.
def check(n: int) -> None:
    assert n in range(n, n + 1000000)
    assert n + 1000000 not in range(n, n + 1000000)


check(7)
