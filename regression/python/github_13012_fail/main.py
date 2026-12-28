# The parameter is still b"abc", so its first byte is 97.
b = b"abc"


def f(x: bytes) -> int:
    global b
    b = b"xyz"
    return x[0]


assert f(b) == 120
