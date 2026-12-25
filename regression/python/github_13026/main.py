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
