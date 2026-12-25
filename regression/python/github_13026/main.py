# A slice of a bytes literal is bytes, so an argument holding one is read before
# a later argument's call rebinds it (#13026).
b = b"abcde"[0:3]


def g() -> int:
    global b
    b = b"xyzde"[0:3]
    return 1


def f(x: bytes, k: int) -> int:
    return x[0]


assert f(b, g()) == 97
assert f(b, 1) == 120


def local() -> int:
    c = b"abcde"[0:3]

    def change() -> int:
        nonlocal c
        c = b"xyzde"[0:3]
        return 1

    return f(c, change())


assert local() == 97

d = b"abcde"[0:3]
first = d[0]
d = b"pqrst"[1:5]
assert first == 97 and d[0] == 113 and len(d) == 4
