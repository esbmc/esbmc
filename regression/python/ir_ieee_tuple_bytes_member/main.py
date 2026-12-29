# bytes in a tuple compare by content, at any depth.
def check() -> None:
    b = b"ab"
    c = b"ab"
    d = b"ac"
    assert (b, 1) == (c, 1)
    assert ((b, 1), 2) == ((c, 1), 2)
    assert ((b, 1), 2) != ((d, 1), 2)
    assert (b, 1) in ((c, 1), 2)


check()
