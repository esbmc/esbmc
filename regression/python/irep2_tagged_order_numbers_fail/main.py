def pick(n: int):
    if n == 0:
        return 1
    if n == 1:
        return 2.5
    if n == 2:
        return True
    return "a"


def less(a: int, b: int) -> bool:
    x = pick(a)
    y = pick(b)
    try:
        return x < y
    except TypeError:
        return False


def below_two(a: int) -> bool:
    x = pick(a)
    try:
        return x < 2
    except TypeError:
        return False


assert less(0, 1)
assert not below_two(2)
