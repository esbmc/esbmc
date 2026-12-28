# A str argument is the same object as the variable passed.
s = "abc"


def same(x: str) -> bool:
    return x is s


r = same(s)
s = "xyz"
assert r
