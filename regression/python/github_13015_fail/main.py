def eq(x: bytes) -> bool:
    return x == b"abc"


assert eq(b"abc")
assert eq(b"abd")
