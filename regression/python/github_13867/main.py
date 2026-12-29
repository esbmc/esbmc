calls = 0


def pad() -> bytes:
    global calls
    calls = calls + 1
    return b"ab"


assert pad() == b"ab"
assert b"ab" == pad()
assert pad() != b"ac"
assert calls == 3
