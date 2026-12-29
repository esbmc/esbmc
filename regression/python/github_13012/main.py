# A parameter keeps the str or bytes passed to it when the global is rebound.
b = b"abc"
s = "abc"
t = "abc"
u = "abc"
v = "abc"


def first(x: bytes) -> int:
    global b
    b = b"xyz"
    return x[0]


class Box:

    def __init__(self, x: str) -> None:
        self.x = x

    def same(self, x: str) -> bool:
        global s
        s = "xyz"
        return x == "abc"


def identity(x: str) -> str:
    return x


def pass_global() -> str:
    return identity(u)


def pass_rebound() -> str:
    return identity(v)


def rebind() -> None:
    global u
    u = "xyz"


assert first(b) == 97
assert b[0] == 120

box = Box(t)
t = "xyz"
assert box.x == "abc"
assert box.same(s)
assert s == "xyz"

r = pass_global()
rebind()
assert r == "abc"

q = pass_rebound()
v = "xyz"
assert v == "xyz"
assert q == "abc"
