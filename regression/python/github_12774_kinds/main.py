# Each call reads its bytes argument before a later argument's call (#12774).
b = b"abc"


def g() -> int:
    global b
    b = b"xyz"
    return 1


def f(x: bytes, k: int) -> int:
    return x[0] + k


class Holder:

    def m(self, x: bytes, k: int) -> int:
        return x[0] + k


def local() -> int:
    c = b"abc"

    def change() -> int:
        nonlocal c
        c = b"xyz"
        return 1

    return f(c, change())


ops = {"f": f}
h = Holder()

assert f(x=b, k=g()) == 98
assert f(k=g(), x=b) == 121
b = b"abc"
assert h.m(b, g() + 1) == 99
b = b"abc"
assert ops["f"](b, g() + 0) == 98
b = b"abc"
assert f(b, f(b, g())) == 195
b = b"abc"
i = 0
while f(b, g()) < 121:
    i += 1
assert i == 1
assert local() == 98
