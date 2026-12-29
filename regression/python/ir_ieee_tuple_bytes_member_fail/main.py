# b and c hold the same bytes, so the tuples are equal.
def check() -> None:
    b = b"ab"
    c = b"ab"
    assert (b, 1) != (c, 1)


check()
