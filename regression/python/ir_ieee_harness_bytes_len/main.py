def f(data: bytes) -> int:
    return len(data)
assert f(b"ab") == 2
