def f(b: bytes) -> int:
    return len(b)


x: bytes = b"ab"
assert f(x) == 2
