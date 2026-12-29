# A walrus in an operand that may be skipped has no one length after it, so it
# is refused (#13014).
def size(c: bool) -> int:
    b = b"ab"
    if c and (b := b"xyz"):
        pass
    return len(b)


assert size(False) == 2
