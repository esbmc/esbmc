def pair() -> tuple:
    return (1, 2)


x = 1 if pair() else 2
assert x == 1
