def keep(x: float):
    if x > 0:
        return x
    return 1


a = keep(2.5)
assert type(a) == float
