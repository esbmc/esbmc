data = b" ab,cb "
assert data.upper() == b" AB,CB "
assert data.replace(b"b", b"xy") == b" axy,cxy "
assert data.strip() == b"ab,cb"
assert b"ab".upper() * 0 == b""
assert data.endswith(b"b ")
assert b"ab".find(b"b") == 1
assert not b"a1".isalpha()


def pad() -> bytes:
    word = b"ab"
    return word.ljust(4, b".")


padded = pad()
assert len(padded) == 4 and padded[2] == 46
