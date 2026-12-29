def half(x: int):
    if x > 0:
        return x
    return 0.5


a = half(3)
assert isinstance(a, int)
