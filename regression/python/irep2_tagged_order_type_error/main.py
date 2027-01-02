def pick(c: bool):
    if c:
        return 1
    return "a"


def orders(a: bool, b: bool) -> bool:
    x = pick(a)
    y = pick(b)
    try:
        x < y
    except TypeError:
        return False
    return True


assert orders(True, True)
assert orders(False, False)
assert not orders(True, False)
assert not orders(False, True)
