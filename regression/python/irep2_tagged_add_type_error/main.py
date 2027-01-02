def pick(c: bool):
    if c:
        return 1
    return "a"


def adds(a: bool, b: bool) -> bool:
    x = pick(a)
    y = pick(b)
    try:
        x + y
    except TypeError:
        return False
    return True


assert adds(True, True)
assert adds(False, False)
assert not adds(True, False)
assert not adds(False, True)
