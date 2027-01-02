def len(x, y):
    return x + y


def apply(abs) -> int:
    return abs(1, 2)


assert len(1, 2) == 3
assert apply(lambda a, b: a * b) == 2
