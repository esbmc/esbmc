# A str argument is copied after an earlier call in the enclosing expression (#12773).
n = 0
s = "ab"


def t() -> int:
    global n, s
    n += 1
    s = "yz"
    return n


def same(a: str, b: int) -> bool:
    return a == "ab"


def u() -> int:
    global s
    s = "yz"
    return 1


def second(a: int, b: bool) -> bool:
    return b


class Holder:

    def __init__(self) -> None:
        self.op = same


checks = {"same": same}
h = Holder()

r = second(u(), h.op(s, t() + 0))
assert r
