# A function reads the str its global holds when it runs.
s = "ab"


def shout() -> str:
    return s + "!"


def size() -> int:
    return len(s)


def is_ab() -> bool:
    return s == "ab"


assert shout() == "ab!"
assert is_ab()
s = "xyz"
assert shout() == "xyz!"
assert size() == 3
assert not is_ab()
