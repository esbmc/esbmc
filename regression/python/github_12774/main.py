# A bytes argument is read before a later argument's call rebinds it (#12774).
b = b"abc"


def g() -> int:
    global b
    b = b"xyz"
    return 1


def f(x: bytes, k: int) -> int:
    return x[0]


assert f(b, g()) == 97
assert f(b, 1) == 120
