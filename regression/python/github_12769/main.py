calls = 0


def bump() -> int:
    global calls
    calls = calls + 1
    return 5


def tick() -> int:
    global calls
    calls = calls + 10
    return 0


assert max(1, bump()) == 5
assert calls == 1
assert min(bump(), 9, 7) == 5
assert calls == 2
assert max((1, bump())) == 5
assert calls == 3
# An earlier operand is read before a later operand's call.
assert max(calls, tick()) == 3
assert calls == 13
