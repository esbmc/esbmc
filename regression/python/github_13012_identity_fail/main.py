# A str argument is the same object as the variable passed.
s = "abc"


def differs(x: str) -> bool:
    return x is not s


r = differs(s)
s = "xyz"
assert r
