# A returned parameter keeps its str when the variable passed is rebound by its
# own function, by a loop, or through nonlocal.


def identity(x: str) -> str:
    return x


def rebound() -> str:
    s = "abc"
    r = identity(s)
    s = "xyz"
    assert s == "xyz"
    return r


def through_nonlocal() -> bool:
    s = "abc"

    def same(x: str) -> bool:
        nonlocal s
        s = "xyz"
        return x == "abc"

    return same(s)


assert rebound() == "abc"
assert through_nonlocal()

first = ""
for i in range(2):
    word = "abc" if i == 0 else "xyz"
    if i == 0:
        first = identity(word)
assert first == "abc"
