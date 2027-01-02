# A bytes rebound to another length in a branch has no one length after it, so
# the rebinding is refused (#13014).
def first(c: bool) -> int:
    b = b"abc"
    if c:
        b = b"pqrst"
    return b[0]


assert first(False) == 97
