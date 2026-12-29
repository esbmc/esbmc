def keep(x: int):
    if x > 0:
        return x
    return 1


a = keep(3)
assert isinstance(a, int)
assert a == 4
