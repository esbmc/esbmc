# The inner tuples tie, so 2 < 3 decides the order.
def check(a: int) -> None:
    assert not ((a, 1), 2) < ((2**70, 1), 3)


check(2**70)
