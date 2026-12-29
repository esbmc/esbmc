def eq(x: bytes) -> bool:
    return x == b"abc"


def ne(x: bytes) -> bool:
    return b"abc" != x


assert eq(b"abc")
assert not eq(b"abd")
assert not eq(b"ab")
assert not ne(b"abc")
assert ne(b"abcd")
