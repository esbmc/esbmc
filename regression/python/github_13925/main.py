calls = 0


def data() -> bytes:
    global calls
    calls += 1
    return b"ab"


assert data() + b"c" == b"abc"
assert calls == 1
assert data() + data() == b"abab"
assert calls == 3
assert data() * 2 == b"abab"
assert calls == 4


def pick(more: bool) -> bool:
    text = data() + b"c" if more else b"abc"
    return text == b"abc"


assert pick(False) and calls == 4
assert pick(True) and calls == 5
