calls: int = 0
hits: int = 0


def g() -> int:
    global calls
    calls += 1
    return 2


def h() -> int:
    global hits
    hits += 1
    return 3


assert not (5 < g() < h() < 9)
x: int = 0
ok: bool = x > 0 and 0 < g() < 5
assert not ok
assert hits == 0
assert calls == 2
