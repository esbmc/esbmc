def first(x):
    return x[0]


r = first(b"abc")
assert r == 97


def second(x: bytes):
    return x[1]


assert second(b"xyz") == 121
