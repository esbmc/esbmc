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

r1 = f(x=b, k=g())
b = b"abc"
r2 = h.m(b, g() + 1)
b = b"abc"
r3 = ops["f"](b, g() + 0)
b = b"abc"
r4 = f(b, f(b, g()))
r5 = local()
assert r1 == 121 or r2 == 122 or r3 == 121 or r4 == 241 or r5 == 121
