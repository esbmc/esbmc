# Tested in place, the and/or keeps reading each operand's own truth.
def f(t: str) -> bool:
    if t and t[0] == "a":
        return True
    return False


assert not f("")
assert f("ab")
assert not f("b")
