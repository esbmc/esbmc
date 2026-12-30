def nth(k: int) -> str:
    v = "abc"[k]
    c = v
    assert len(c) == 1
    return c + "x"


def rebind() -> None:
    v = "abc"[0]
    assert v.upper() == "A"
    v = "hello"
    assert v == "hello"


letter = "abc"[1]
copy = letter
assert copy == "b"
assert letter + "x" == "bx"
assert nth(2) == "cx"
rebind()
