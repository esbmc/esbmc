calls: int = 0
hits: int = 0
log: list[int] = []


def g() -> int:
    global calls
    calls += 1
    return 2


def h() -> int:
    global hits
    hits += 1
    return 3


def half() -> float:
    global calls
    calls += 1
    return 0.5


def name() -> str:
    log.append(3)
    return "m"


def f() -> int:
    log.append(1)
    return 1


def k() -> int:
    log.append(2)
    return 2


assert 0 < g() < 5
assert calls == 1
assert 0 < g() < h() < 9
assert calls == 2 and hits == 1
assert not (5 < g() < h() < 9)
assert calls == 3 and hits == 1
assert not (0 < g() < 1 < h())
assert calls == 4 and hits == 1
assert 0 < g() + 1 < h() + 1 < 9
assert calls == 5 and hits == 2
assert 0 < half() < 1
assert calls == 6

assert f() < k() < 5
assert log == [1, 2]

x: int = 0
ok: bool = x > 0 and 0 < g() < 5
assert not ok
assert calls == 6

n: int = 0
while 0 < g() < 5 and n < 3:
    n += 1
assert n == 3 and calls == 10

y: int = 4
assert 1 < 2 < y < 5 <= y + 1
assert "a" < name() < "z"
