def f() -> int:
    return 1


def g() -> int:
    return 2


ls = [g]
ls.insert(1, f)
assert ls[1]() == 1
