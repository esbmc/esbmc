# The inner tuples tie, so 2 < 3 decides the order.
def check(one: int) -> None:
    assert not ((one, 1), 2) < ((1.0, 1), 3)


check(1)
