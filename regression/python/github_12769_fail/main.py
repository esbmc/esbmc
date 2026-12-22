calls = 0


def bump() -> int:
    global calls
    calls = calls + 1
    return 5


assert max(1, bump()) == 5
assert calls == 2
