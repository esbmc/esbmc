# (1, 1) == (1.0, 1), so the outer tuples are equal.
def check(one: int) -> None:
    assert ((one, 1), 2) != ((1.0, 1), 2)


check(1)
