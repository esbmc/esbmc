def f(data: bytes) -> int:
    assert len(data) < 4
    return len(data)
f(b"abcd")
