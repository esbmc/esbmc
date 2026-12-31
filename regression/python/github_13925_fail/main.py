calls = 0


def data() -> bytes:
    global calls
    calls += 1
    return b"ab"


text = data() + b"c"
assert calls == 2
